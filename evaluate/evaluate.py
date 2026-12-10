import abc
import math
from dataclasses import dataclass, field
import time
from typing import Any, Callable, override

import numpy as np
import torch
from torchvision.ops import box_iou
from dataformat.dataformat import *
from dataformat.dataformat import Annotation


class EvaluationGroup:
    """
    Define an evaluation group.
    An evaluation group is defined by a boolean function that determine if the
    given annotation is part of the group.
    """
    def __init__(self, name: str, func: Callable):
        self.name = name
        self.func = func

    def is_applicable(self, pair: Pair):
        return self.func(pair)

    @classmethod
    def ALL(cls) -> "EvaluationGroup":
        return cls("ALL", lambda _: True)

    @classmethod
    def VISIBLE_GROUP(cls) -> "EvaluationGroup":
        return cls("VISIBLE", lambda pair: pair.counterpart.visible and not pair.fastened)

    @classmethod
    def INVISIBLE_GROUP(cls) -> "EvaluationGroup":
        return cls("INVISIBLE", lambda pair: not pair.counterpart.visible and not pair.fastened)

    @classmethod
    def FASTENED_GROUP(cls) -> "EvaluationGroup":
        return cls("FASTENED", lambda pair: pair.fastened)


class RunningEvaluation:
    def __init__(self, group, nb_ground_truths):
        self.group = group
        self.nb_ground_truths = nb_ground_truths
        self.nb_matched = 0
        self.nb_predictions = 0
        self.previous_recall = 0.0
        self.AP = 0.0

    @property
    def recall(self):
        return self.nb_matched / self.nb_ground_truths if self.nb_ground_truths > 0 else 0.0

    @property
    def precision(self):
        return self.nb_matched / self.nb_predictions if self.nb_predictions > 0 else 0.0

    def update_AP(self):
        self.AP += (self.recall - self.previous_recall) * self.precision
        self.previous_recall = self.recall


@dataclass
class EvaluationResult:
    nb_gt: int = 0
    nb_matched: int = 0
    precision: float = 0.0
    recall: float = 0.0
    AP: float = 0.0

    @property
    def F1(self) -> float:
        if self.precision + self.recall == 0:
            return 0
        return 2 * (self.precision * self.recall) / (self.precision + self.recall)

    def to_dict(self):
        return {
            "precision": self.precision,
            "recall": self.recall,
            "F1": self.F1,
            "AP": self.AP
        }

    @classmethod
    def from_running(cls, other: RunningEvaluation):
        return cls(
            nb_gt=other.nb_ground_truths,
            nb_matched=other.nb_matched,
            precision=other.precision,
            recall=other.recall,
            AP=other.AP
        )

    def __add__(self, other: "EvaluationResult"):
        return EvaluationResult(
            other.nb_gt,
            other.nb_matched,
            self.precision + other.precision,
            self.recall + other.recall,
            self.AP + other.AP
        )

    def __truediv__(self, n: int | float):
        return EvaluationResult(
            self.nb_gt,
            self.nb_matched,
            self.precision / n,
            self.recall / n,
            self.AP / n
        )


class PairWrapper:
    """
    A wrapper around the Pair class that adds an image ID.
    For the evaluation, we need to know which pair belongs to which image.
    """
    def __init__(self, pair: Pair, image_id: str):
        self.pair = pair
        self.image_id = image_id

    @property
    def button(self) -> Button:
        return self.pair.button

    @property
    def counterpart(self) -> Counterpart:
        return self.pair.counterpart

    @property
    def fastened(self) -> bool:
        return self.pair.fastened


class Prediction:
    BOX_FORMAT = "cxcywh"

    def __init__(self, button_box, counterpart_box, confidence, image_id, query_id):
        """
        Represents a single prediction of the model.
          button_box: cxcywh
          counterpart_box: cxcywh
        """
        self.button_box = button_box # cxcywh
        self.counterpart_box = counterpart_box # cxcywh
        self.confidence = confidence
        self.image_id = image_id
        self.query_id = query_id

    @classmethod
    def from_outputs(cls, outputs: dict, image_id) -> list["Prediction"]:
        pred_boxes = outputs["pred_boxes"].detach().cpu() # [B, Q, RpQ, 4]
        probs = outputs["pred_logits"].softmax(-1).detach().cpu() # [B, Q, num_classes+1]
        assert pred_boxes.shape[0] == 1, "Only batch size 1 is supported"
        # get the boxes with the right classes only
        confidence = probs[0, ..., 0] # [Q]
        object_boxes = pred_boxes[0] # [Q, RpQ, 4]
        # for each prediction of the batch
        predictions = []
        for query_id, (conf, pred) in enumerate(zip(confidence, object_boxes)):
            button_box, counterpart_box = pred # [RpQ, 4]
            prediction = cls(
                button_box=button_box,
                counterpart_box=counterpart_box,
                confidence=conf.item(),
                image_id=image_id,
                query_id=query_id
            )
            predictions.append(prediction)
        return predictions



@dataclass
class Metric:
    TP: int
    TN: int
    FP: int
    FN: int

    @classmethod
    def empty(cls) -> "Metric":
        return cls(0, 0, 0, 0)

    @property
    def precision(self) -> float:
        return float(self.TP) / (self.TP + self.FP)

    @property
    def recall(self) -> float:
        return float(self.TP) / (self.TP + self.FN)

    @property
    def F1(self) -> float:
        return 2 * (self.precision * self.recall) / (self.precision + self.recall)

    def __add__(self, other: "Metric") -> "Metric":
        return Metric(
            self.TP + other.TP,
            self.TN + other.TN,
            self.FP + other.FP,
            self.FN + other.FN
        )


@dataclass
class MetricCollection:
    data: list[Metric] = field(default_factory=list)

    def add(self, *args):
        self.data.extend(*args)

    @property
    def average_precision(self) -> float:
        return sum(m.precision for m in self.data) / len(self.data)

    @property
    def average_recall(self) -> float:
        return sum(m.recall for m in self.data) / len(self.data)

    @property
    def average_F1(self) -> float:
        return sum(m.F1 for m in self.data) / len(self.data)


def flatten(data):
    results = {}
    for elem in data:
        for key, value in elem.items():
            if key not in results:
                results[key] = []
            results[key].append(value)
    return results


def flatten_data(data, reduce) -> Any:
    if len(data) == 0 or not isinstance(data[0], dict): return reduce(torch.tensor(data))
    flattened = flatten(data)
    results = {}
    for key, value in flattened.items():
        results[key] = flatten_data(value, reduce)
    return results


class Evaluation(abc.ABC):
    @abc.abstractmethod
    def evaluate(self, predictions: list[Prediction], annotations: list[PairWrapper]) -> Any:
        pass

    @staticmethod
    def DEFAULT_EVALUATION_GROUP() -> list[EvaluationGroup]:
        return [EvaluationGroup.ALL()]

    def filter_confidence(self, predictions: list[Prediction], threshold: float):
        """
        Filters the predictions whose confidences are above the given threshold.
        """
        result = []
        for predicton in predictions:
            if predicton.confidence >= threshold:
                result.append(predicton)
        return result

    def sort_by_confidence(self, predictions: list[Prediction], ascending: bool = True):
        """
        Sort the given predictions by their confidence, in the given order.
        """
        return sorted(predictions, key=lambda p: p.confidence, reverse=not ascending)

    def _get_groups(self, groups: list[EvaluationGroup] | None):
        result = self.DEFAULT_EVALUATION_GROUP()
        result.extend(group for group in (groups or []) if group.name != "ALL")
        return result

    def _group_mean(self, metrics: list[dict], group_names: list[str]):
        """
        Compute the mean value over n metrics for each group.
        """
        n_metrics = len(metrics)
        results = {group_name: EvaluationResult() for group_name in group_names}
        for metric in metrics:
            for group_name, value in metric.items():
                results[group_name] += value / n_metrics
        return results

    def _group_increment_predictions(self, groups: dict[str, RunningEvaluation]):
        for running in groups.values():
            running.nb_predictions += 1


class AttentionEvaluation(abc.ABC):
    def __init__(self, confidence_threshold: float = 0.0):
        self.confidence_threshold = confidence_threshold

    @abc.abstractmethod
    def evaluate(self, outputs: list[tuple[Annotation, dict]]) -> Any:
        pass


class PairIoUEvaluation(Evaluation):
    """
    Computes the non-interpolated AP, based on IoU metric, at a given IoU threshold.
    Evaluation based on the IoU between predicted and ground truth bounding boxes.
    The evaluation is based on greedy matching.
    Given a set of predictions and a set of ground truth annotations:
    - sort predictions by confidence (highest to lowest)
    - for each prediction:
        - compute the IoU to all unmatched ground truth annotations
        - filter the predictions whose IoUs are above the threshold
        - match the prediction to the closest ground truth annotation (max then argmax)
    """
    
    def __init__(self, iou_threshold: float, groups: list[EvaluationGroup] | None = None):
        self.iou_threshold = iou_threshold
        self.groups = self._get_groups(groups)

    @override
    def evaluate(self, predictions: list[Prediction], annotations: list[PairWrapper]):
        # define the groups
        groups = {}
        for group in self.groups:
            group_annotations = [annotation for annotation in annotations if group.is_applicable(annotation.pair)]
            groups[group.name] = RunningEvaluation(group, len(group_annotations))
        # sort by highest confidence order
        predictions = self.sort_by_confidence(predictions, ascending=False)
        matched = torch.zeros(len(annotations), dtype=torch.bool)
        # compute the AP based on greedy matching
        for prediction in predictions:
            # get the annotations corresponding to the image of the prediction
            image_ann_indices = torch.tensor([index for index, pair in enumerate(annotations) if pair.image_id == prediction.image_id])
            pred_annotations = [pair for pair in annotations if pair.image_id == prediction.image_id]
            if not pred_annotations: # no ground truth for this image, we skip it
                self._group_increment_predictions(groups)
                continue
            # get the button and counterpart bboxes (single tensor)
            pred_button_bbox = prediction.button_box # [4]
            pred_counterpart_bbox = prediction.counterpart_box # [4]
            # get the ground truth button and counterpart IoU (list of tensors)
            gt_button_bboxes = torch.stack([pair.button.bbox.to_tensor() for pair in pred_annotations]) # [num_gt, 4]
            gt_counterpart_bboxes = torch.stack([pair.counterpart.bbox.to_tensor() for pair in pred_annotations]) # [num_gt, 4]
            # compute the IoU for each ground truth with the predicted button and counterpart
            ious_button = box_iou(pred_button_bbox[None, :], gt_button_bboxes, fmt=prediction.BOX_FORMAT)[0] # [num_gt]
            ious_counterpart = box_iou(pred_counterpart_bbox[None, :], gt_counterpart_bboxes, fmt=prediction.BOX_FORMAT)[0] # [num_gt]
            ious_button[matched[image_ann_indices]] = -1.0
            ious_counterpart[matched[image_ann_indices]] = -1.0
            keep = (ious_button >= self.iou_threshold) & (ious_counterpart >= self.iou_threshold)
            if not keep.any():
                self._group_increment_predictions(groups)
                continue
            kept_together = torch.min(ious_button, ious_counterpart)
            kept_together[~keep] = -1.0
            _, best_gt_index = kept_together.max(dim=0)
            matched[image_ann_indices[best_gt_index]] = True
            # group update
            annotation = pred_annotations[best_gt_index]
            for running in groups.values():
                if not running.group.is_applicable(annotation.pair):
                    continue
                running.nb_predictions += 1
                running.nb_matched += 1
                running.update_AP()
        return {name: EvaluationResult.from_running(running) for name, running in groups.items()}


class PairDistanceEvaluation(Evaluation):
    """
    Computes the non-interpolated AP, based on Euclidean distance metric, at a given distance threshold.
    Evaluation based on the distance between predicted and ground truth bounding boxes.
    The evaluation is based on greedy matching.
    Given a set of predictions and a set of ground truth annotations:
    - sort predictions by confidence (highest to lowest)
    - for each prediction:
        - compute the distance to all unmatched ground truth annotations
        - filter the predictions whose distances are below the threshold
        - match the prediction to the closest ground truth annotation (max then argmin)
    """

    def __init__(self, distance_threshold: float, image_size: int = 512, groups: list[EvaluationGroup] | None = None):
        self.distance_threshold = distance_threshold
        self.image_size = image_size
        self.groups = self._get_groups(groups)

    @override
    def evaluate(self, predictions: list[Prediction], annotations: list[PairWrapper]):
        # define the groups
        groups = {}
        for group in self.groups:
            group_annotations = [annotation for annotation in annotations if group.is_applicable(annotation.pair)]
            groups[group.name] = RunningEvaluation(group, len(group_annotations))
        # sort by highest confidence order
        predictions = self.sort_by_confidence(predictions, ascending=False)
        matched = torch.zeros(len(annotations), dtype=torch.bool)
        # compute the AP based on greedy matching
        for prediction in predictions:
            # get the annotations corresponding to the image of the prediction
            image_ann_indices = torch.tensor([index for index, pair in enumerate(annotations) if pair.image_id == prediction.image_id])
            pred_annotations = [pair for pair in annotations if pair.image_id == prediction.image_id]
            if not pred_annotations: # no ground truth for this image, we skip it
                self._group_increment_predictions(groups)
                continue
            # get the button and counterpart centers (single tensor)
            pred_button_center = prediction.button_box[:2] # [2]
            pred_counterpart_center = prediction.counterpart_box[:2] # [2]
            # get the ground truth button and counterpart centers (list of tensors)
            gt_button_centers = torch.stack([pair.button.bbox.to_tensor()[:2] for pair in pred_annotations]) # [num_gt, 2]
            gt_counterpart_centers = torch.stack([pair.counterpart.bbox.to_tensor()[:2] for pair in pred_annotations]) # [num_gt, 2]
            # compute for each ground truth the distance to the predicted button and counterpart
            distance_button = torch.linalg.vector_norm(
                pred_button_center.unsqueeze(0) - gt_button_centers,
                dim=1
            ) # [num_gt]
            distance_counterpart = torch.linalg.vector_norm(
                pred_counterpart_center.unsqueeze(0) - gt_counterpart_centers,
                dim=1
            ) # [num_gt]
            # already matched ground truths should be ignored (set to infinity)
            distance_button[matched[image_ann_indices]] = math.inf
            distance_counterpart[matched[image_ann_indices]] = math.inf
            # match only if both distances for the button and the counterpart are below the threshold
            keep = (distance_button <= self.distance_threshold / self.image_size) & (distance_counterpart <= self.distance_threshold / self.image_size)
            if not keep.any():
                self._group_increment_predictions(groups)
                continue
            kept_together = torch.max(distance_button, distance_counterpart)
            kept_together[~keep] = math.inf
            _, best_gt_index = kept_together.min(dim=0)
            matched[image_ann_indices[best_gt_index]] = True
            # now we compute the running AP for the groups
            annotation = pred_annotations[best_gt_index]
            for running in groups.values():
                if not running.group.is_applicable(annotation.pair):
                    continue
                running.nb_predictions += 1
                running.nb_matched += 1
                running.update_AP()
        return {name: EvaluationResult.from_running(running) for name, running in groups.items()}


class PairMeanInvisibleCounterpartDistanceEvaluation(Evaluation):
    def __init__(self, distance_threshold: float, image_size: int = 512):
        self.distance_threshold = distance_threshold # the distance threshold only applies to buttons
        self.image_size = image_size

    @override
    def evaluate(self, predictions: list[Prediction], annotations: list[PairWrapper]):
        counterpart_distances = []
        # sort by highest confidence order
        predictions = self.sort_by_confidence(predictions, ascending=False)
        matched = torch.zeros(len(annotations), dtype=torch.bool)
        nb_gt = sum(not ann.fastened and not ann.counterpart.visible for ann in annotations)
        # compute the AP based on greedy matching
        for prediction in predictions:
            # get the annotations corresponding to the image of the prediction
            image_ann_indices = torch.tensor([index for index, pair in enumerate(annotations) if pair.image_id == prediction.image_id])
            pred_annotations = [pair for pair in annotations if pair.image_id == prediction.image_id]
            if not pred_annotations: # no ground truth for this image, we skip it
                continue
            # get the button and counterpart centers (single tensor)
            pred_button_center = prediction.button_box[:2] # [2]
            pred_counterpart_center = prediction.counterpart_box[:2] # [2]
            # get the ground truth button and counterpart centers (list of tensors)
            gt_button_centers = torch.stack([pair.button.bbox.to_tensor()[:2] for pair in pred_annotations]) # [num_gt, 2]
            gt_counterpart_centers = torch.stack([pair.counterpart.bbox.to_tensor()[:2] for pair in pred_annotations]) # [num_gt, 2]
            # compute for each ground truth the distance to the predicted button and counterpart
            distance_button = torch.linalg.vector_norm(
                pred_button_center.unsqueeze(0) - gt_button_centers,
                dim=1
            ) # [num_gt]
            distance_counterpart = torch.linalg.vector_norm(
                pred_counterpart_center.unsqueeze(0) - gt_counterpart_centers,
                dim=1
            ) # [num_gt]
            # already matched ground truths should be ignored (set to infinity)
            distance_button[matched[image_ann_indices]] = math.inf
            distance_counterpart[matched[image_ann_indices]] = math.inf
            # match only if both distances for the button and the counterpart are below the threshold
            keep = (distance_button <= self.distance_threshold / self.image_size)
            if not keep.any():
                continue
            _, best_gt_index = distance_button.min(dim=0)
            matched[image_ann_indices[best_gt_index]] = True
            d_counterpart = distance_counterpart[best_gt_index] # we get the distance to the counterpart
            # now we compute the running AP for the groups
            annotation = pred_annotations[best_gt_index]
            if not annotation.counterpart.visible and not annotation.fastened:
                counterpart_distances.append(d_counterpart)
        counterpart_distances = np.array(counterpart_distances)
        N = len(counterpart_distances)
        cummulative = np.sort(counterpart_distances) * self.image_size
        leq_3px = (cummulative <= 3).sum() / N
        leq_5px = (cummulative <= 5).sum() / N
        leq_10px = (cummulative <= 10).sum() / N
        return {
            "mean": np.mean(counterpart_distances) * self.image_size,
            "median": np.median(counterpart_distances) * self.image_size,
            "std": np.std(counterpart_distances) * self.image_size,
            "n": N,
            "nb_gt": nb_gt,
            "leq_3px": leq_3px,
            "leq_5px": leq_5px,
            "leq_10px": leq_10px
        }



class IndividualButtonEvaluation(Evaluation):
    """
    Computes the non-interpolated AP, based on distance metric, at a given distance threshold.
    """
    
    def __init__(self, distance_threshold: float, image_size: int = 512):
        self.distance_threshold = distance_threshold
        self.image_size = image_size

    @override
    def evaluate(self, predictions: list[Prediction], annotations: list[PairWrapper]):
        evaluation = RunningEvaluation(EvaluationGroup("ALL", lambda _: True), len(annotations))
        # sort by highest confidence order
        predictions = self.sort_by_confidence(predictions, ascending=False)
        matched = torch.zeros(len(annotations), dtype=torch.bool)
        # compute the AP based on greedy matching
        for prediction in predictions:
            # get the annotations corresponding to the image of the prediction
            image_ann_indices = torch.tensor([index for index, pair in enumerate(annotations) if pair.image_id == prediction.image_id])
            pred_annotations = [pair for pair in annotations if pair.image_id == prediction.image_id]
            if not pred_annotations: # no ground truth for this image, we skip it
                evaluation.nb_predictions += 1
                continue
            # get the button and counterpart centers (single tensor)
            pred_button_center = prediction.button_box[:2] # [2]
            pred_counterpart_center = prediction.counterpart_box[:2] # [2]
            # get the ground truth button and counterpart centers (list of tensors)
            gt_button_centers = torch.stack([pair.button.bbox.to_tensor()[:2] for pair in pred_annotations]) # [num_gt, 2]
            gt_counterpart_centers = torch.stack([pair.counterpart.bbox.to_tensor()[:2] for pair in pred_annotations]) # [num_gt, 2]
            # compute for each ground truth the distance to the predicted button and counterpart
            distance_button = torch.linalg.vector_norm(
                pred_button_center.unsqueeze(0) - gt_button_centers,
                dim=1
            ) # [num_gt]
            # already matched ground truths should be ignored (set to infinity)
            distance_button[matched[image_ann_indices]] = math.inf
            # match only if both distances for the button and the counterpart are below the threshold
            keep = (distance_button <= self.distance_threshold / self.image_size)
            if not keep.any():
                evaluation.nb_predictions += 1
                continue
            _, best_gt_index = distance_button.min(dim=0)
            matched[image_ann_indices[best_gt_index]] = True
            # now we compute the running AP for the groups
            annotation = pred_annotations[best_gt_index]
            evaluation.nb_predictions += 1
            evaluation.nb_matched += 1
            evaluation.update_AP()
        return {"ALL": EvaluationResult.from_running(evaluation)}


class IndividualCounterpartEvaluation(Evaluation):
    """
    Computes the non-interpolated AP, based on distance metric, at a given distance threshold.
    """
    
    def __init__(self, distance_threshold: float, image_size: int = 512):
        self.distance_threshold = distance_threshold
        self.image_size = image_size

    @override
    def evaluate(self, predictions: list[Prediction], annotations: list[PairWrapper]):
        evaluation = RunningEvaluation(EvaluationGroup("ALL", lambda _: True), len(annotations))
        # sort by highest confidence order
        predictions = self.sort_by_confidence(predictions, ascending=False)
        matched = torch.zeros(len(annotations), dtype=torch.bool)
        # compute the AP based on greedy matching
        for prediction in predictions:
            # get the annotations corresponding to the image of the prediction
            image_ann_indices = torch.tensor([index for index, pair in enumerate(annotations) if pair.image_id == prediction.image_id])
            pred_annotations = [pair for pair in annotations if pair.image_id == prediction.image_id]
            if not pred_annotations: # no ground truth for this image, we skip it
                evaluation.nb_predictions += 1
                continue
            # get the button and counterpart centers (single tensor)
            pred_counterpart_center = prediction.counterpart_box[:2] # [2]
            # get the ground truth button and counterpart centers (list of tensors)
            gt_counterpart_centers = torch.stack([pair.counterpart.bbox.to_tensor()[:2] for pair in pred_annotations]) # [num_gt, 2]
            # compute for each ground truth the distance to the predicted button and counterpart
            distance_counterpart = torch.linalg.vector_norm(
                pred_counterpart_center.unsqueeze(0) - gt_counterpart_centers,
                dim=1
            ) # [num_gt]
            # already matched ground truths should be ignored (set to infinity)
            distance_counterpart[matched[image_ann_indices]] = math.inf
            # match only if both distances for the button and the counterpart are below the threshold
            keep = (distance_counterpart <= self.distance_threshold / self.image_size)
            if not keep.any():
                evaluation.nb_predictions += 1
                continue
            _, best_gt_index = distance_counterpart.min(dim=0)
            matched[image_ann_indices[best_gt_index]] = True
            # now we compute the running AP for the groups
            annotation = pred_annotations[best_gt_index]
            evaluation.nb_predictions += 1
            evaluation.nb_matched += 1
            evaluation.update_AP()
        return {"ALL": EvaluationResult.from_running(evaluation)}


class PairIoUAllEvaluation(Evaluation):
    """
    Runs all the evaluations based on IoU metric, at the IoU thresholds 0.5, 0.75 and 0.9.
    It also computes the mean AP over all three thresholds.
    Due to the small size of counterparts, 90% threshold may be very noisy.
    """
    def __init__(self, confidence_threshold: float = 0.0, groups: list[EvaluationGroup] | None = None):
        self.confidence_threshold = confidence_threshold
        self.groups = self._get_groups(groups)

    @override
    def evaluate(self, predictions: list[Prediction], annotations: list[PairWrapper]):
        """
        Evaluate the given predictions against the given annotations.
        Returns a dictionnary in the following format:
        {
            "<group_name>": {
                "AP_50": EvaluationResult,
                "AP_75": EvaluationResult,
                "AP_90": EvaluationResult,
                "AP": EvaluationResult
            }
        }
        """
        predictions = self.filter_confidence(predictions, self.confidence_threshold)
        ap_50_evaluator = PairIoUEvaluation(iou_threshold=0.5, groups=self.groups)
        ap_75_evaluator = PairIoUEvaluation(iou_threshold=0.75, groups=self.groups)
        ap_90_evaluator = PairIoUEvaluation(iou_threshold=0.9, groups=self.groups)
        AP_50 = ap_50_evaluator.evaluate(predictions, annotations)
        AP_75 = ap_75_evaluator.evaluate(predictions, annotations)
        AP_90 = ap_90_evaluator.evaluate(predictions, annotations)
        group_names = list(group.name for group in self.groups)
        AP = self._group_mean([AP_50, AP_75, AP_90], group_names) # type: ignore
        metrics = {
            name: {
                "AP_50": AP_50[name].to_dict(), # type: ignore
                "AP_75": AP_75[name].to_dict(), # type: ignore
                "AP_90": AP_90[name].to_dict(), # type: ignore
                "AP": AP[name].to_dict()
            } for name in group_names
        }
        return metrics



class PairDistanceAllEvaluation(Evaluation):
    """
    Runs all the evaluations based on distance metric, at the thresholds 1, 3, 5 and 10 pixels.
    It also computes the mean AP over all four thresholds.
    Note on the choice of the thresholds:
    - we assume images are of size 512x512
    - rescaling to 512x512 degrades the image quality
    - counterparts are of mean size 5x11 pixels
    - counterparts are less evident targets than buttons
    - counterparts may be occluded and therefore invisible
    - counterparts are therefore very small relative to the image size
    Therefore 1 pixel is very strict and should not be relied on in practice.
    The thresholds 3 and 5 pixels are the most relevant here.
    The threshold 10 pixels is lenient.
    """
    def __init__(self, confidence_threshold: float = 0.0, groups: list[EvaluationGroup] | None = None):
        self.confidence_threshold = confidence_threshold
        self.groups = self._get_groups(groups)

    @override
    def evaluate(self, predictions: list[Prediction], annotations: list[PairWrapper]):
        predictions = self.filter_confidence(predictions, self.confidence_threshold)
        ap_1_evaluator = PairDistanceEvaluation(distance_threshold=1.0, groups=self.groups)
        ap_3_evaluator = PairDistanceEvaluation(distance_threshold=3.0, groups=self.groups)
        ap_5_evaluator = PairDistanceEvaluation(distance_threshold=5.0, groups=self.groups)
        ap_10_evaluator = PairDistanceEvaluation(distance_threshold=10.0, groups=self.groups)
        # launch parallel tasks
        AP_1 = ap_1_evaluator.evaluate(predictions, annotations)
        AP_3 = ap_3_evaluator.evaluate(predictions, annotations)
        AP_5 = ap_5_evaluator.evaluate(predictions, annotations)
        AP_10 = ap_10_evaluator.evaluate(predictions, annotations)
        group_names = list(group.name for group in self.groups)
        AP = self._group_mean([AP_1, AP_3, AP_5, AP_10], group_names) # type: ignore
        metrics = {
            name: {
                "AP_1": AP_1[name].to_dict(), # type: ignore
                "AP_3": AP_3[name].to_dict(), # type: ignore
                "AP_5": AP_5[name].to_dict(), # type: ignore
                "AP_10": AP_10[name].to_dict(), # type: ignore
                "AP": AP[name].to_dict(),
            } for name in group_names
        }
        return metrics


class InvisibleCounterpartDistanceAllEvaluation(Evaluation):
    def __init__(self, confidence_threshold: float = 0.0):
        self.confidence_threshold = confidence_threshold

    @override
    def evaluate(self, predictions: list[Prediction], annotations: list[PairWrapper]):
        predictions = self.filter_confidence(predictions, self.confidence_threshold)
        mean_3_evaluator = PairMeanInvisibleCounterpartDistanceEvaluation(distance_threshold=3.0)
        mean_5_evaluator = PairMeanInvisibleCounterpartDistanceEvaluation(distance_threshold=5.0)
        # launch parallel tasks
        CMD_3 = mean_3_evaluator.evaluate(predictions, annotations)
        CMD_5 = mean_5_evaluator.evaluate(predictions, annotations)
        metrics = {}
        metrics["CMD_3"] = CMD_3
        metrics["CMD_5"] = CMD_5
        return metrics


class IndividualButtonAllEvaluation(Evaluation):
    def __init__(self, confidence_threshold: float = 0.0):
        self.confidence_threshold = confidence_threshold

    @override
    def evaluate(self, predictions: list[Prediction], annotations: list[PairWrapper]):
        predictions = self.filter_confidence(predictions, self.confidence_threshold)
        button_1_evaluator = IndividualButtonEvaluation(distance_threshold=1.0)
        button_3_evaluator = IndividualButtonEvaluation(distance_threshold=3.0)
        button_5_evaluator = IndividualButtonEvaluation(distance_threshold=5.0)
        button_10_evaluator = IndividualButtonEvaluation(distance_threshold=10.0)
        # launch parallel tasks
        IND_BUTTON_1 = button_1_evaluator.evaluate(predictions, annotations)
        IND_BUTTON_3 = button_3_evaluator.evaluate(predictions, annotations)
        IND_BUTTON_5 = button_5_evaluator.evaluate(predictions, annotations)
        IND_BUTTON_10 = button_10_evaluator.evaluate(predictions, annotations)
        metrics = {
            "IND_BUTTON_1": IND_BUTTON_1["ALL"].to_dict(),
            "IND_BUTTON_3": IND_BUTTON_3["ALL"].to_dict(),
            "IND_BUTTON_5": IND_BUTTON_5["ALL"].to_dict(),
            "IND_BUTTON_10": IND_BUTTON_10["ALL"].to_dict()
        }
        return metrics


class IndividualCounterpartAllEvaluation(Evaluation):
    def __init__(self, confidence_threshold: float = 0.0):
        self.confidence_threshold = confidence_threshold

    @override
    def evaluate(self, predictions: list[Prediction], annotations: list[PairWrapper]):
        predictions = self.filter_confidence(predictions, self.confidence_threshold)
        counterpart_1_evaluator = IndividualCounterpartEvaluation(distance_threshold=1.0)
        counterpart_3_evaluator = IndividualCounterpartEvaluation(distance_threshold=3.0)
        counterpart_5_evaluator = IndividualCounterpartEvaluation(distance_threshold=5.0)
        counterpart_10_evaluator = IndividualCounterpartEvaluation(distance_threshold=10.0)
        # launch parallel tasks
        IND_COUNTERPART_1 = counterpart_1_evaluator.evaluate(predictions, annotations)
        IND_COUNTERPART_3 = counterpart_3_evaluator.evaluate(predictions, annotations)
        IND_COUNTERPART_5 = counterpart_5_evaluator.evaluate(predictions, annotations)
        IND_COUNTERPART_10 = counterpart_10_evaluator.evaluate(predictions, annotations)
        metrics = {
            "IND_COUNTERPART_1": IND_COUNTERPART_1["ALL"].to_dict(),
            "IND_COUNTERPART_3": IND_COUNTERPART_3["ALL"].to_dict(),
            "IND_COUNTERPART_5": IND_COUNTERPART_5["ALL"].to_dict(),
            "IND_COUNTERPART_10": IND_COUNTERPART_10["ALL"].to_dict()
        }
        return metrics


class DecoderAttentionEvaluation(AttentionEvaluation):
    """
    We get the mean distance between the predicted button and the sampling locations, weighted by the attention weights.
    The same is done for the predicted counterpart.
    """

    def __init__(self, confidence_threshold: float = 0.9):
        self.confidence_threshold = confidence_threshold

    def _compute_image_mean_distance(self, outputs, layer: int = -1):
        predictions = [pred for pred in Prediction.from_outputs(outputs, image_id="<UNKNOWN>") if pred.confidence >= self.confidence_threshold]
        if not predictions:
            return None, None
        sampling_locations = outputs["decoder_sampling_locations"][layer].detach().cpu() # [B, 2 * Q, n_heads, n_levels, n_points, 2]
        attn_weights = outputs["decoder_attn_maps"][layer].detach().cpu() # [B, 2 * Q, n_heads, n_levels, n_points]
        B, Q2, n_heads, n_levels, n_points, _ = sampling_locations.shape
        sampling_locations = sampling_locations.reshape(B, Q2, n_heads * n_levels * n_points, 2)[0] # [2 * Q, n_heads * n_levels * n_points, 2]
        attn_weights = attn_weights.reshape(B, Q2, n_heads * n_levels * n_points)[0] # [2 * Q, n_heads * n_levels * n_points]
        # compute the distances
        button_distances = []
        counterpart_distances = []
        for prediction in predictions:
            button_sampling_locations = sampling_locations[2 * prediction.query_id] # [n_heads * n_levels * n_points, 2]
            button_center = prediction.button_box[:2] # [2]
            button_distance = torch.linalg.vector_norm(button_sampling_locations - button_center.unsqueeze(0), dim=1, ord=2) # [n_heads * n_levels * n_points]
            counterpart_sampling_locations = sampling_locations[2 * prediction.query_id + 1] # [n_heads * n_levels * n_points, 2]
            counterpart_center = prediction.counterpart_box[:2] # [2]
            counterpart_distance = torch.linalg.vector_norm(counterpart_sampling_locations - counterpart_center.unsqueeze(0), dim=1, ord=2) # [n_heads * n_levels * n_points]
            button_distances.append(button_distance)
            counterpart_distances.append(counterpart_distance)
        all_buttons_weights = attn_weights[[2 * prediction.query_id for prediction in predictions]] # [n_predictions, n_heads * n_levels * n_points]
        all_counterparts_weights = attn_weights[[2 * prediction.query_id + 1 for prediction in predictions]] # [n_predictions, n_heads * n_levels * n_points]
        button_distances = torch.stack(button_distances)
        counterpart_distances = torch.stack(counterpart_distances)
        mean_button_distance = (button_distances * all_buttons_weights).sum() / all_buttons_weights.sum()
        mean_counterpart_distance = (counterpart_distances * all_counterparts_weights).sum() / all_counterparts_weights.sum()
        return mean_button_distance.item(), mean_counterpart_distance.item()

    def _compute_refpoint_mean_distance(self, outputs, layer: int = -1):
        predictions = [pred for pred in Prediction.from_outputs(outputs, image_id="<UNKNOWN>") if pred.confidence >= self.confidence_threshold]
        if not predictions:
            return None, None
        sampling_locations = outputs["decoder_sampling_locations"][layer].detach().cpu() # [B, 2 * Q, n_heads, n_levels, n_points, 2]
        attn_weights = outputs["decoder_attn_maps"][layer].detach().cpu() # [B, 2 * Q, n_heads, n_levels, n_points]
        refpoints = outputs["reference_points"].detach().cpu() # [query_len, 2]
        B, Q2, n_heads, n_levels, n_points, _ = sampling_locations.shape
        sampling_locations = sampling_locations.reshape(B, Q2, n_heads * n_levels * n_points, 2)[0] # [2 * Q, n_heads * n_levels * n_points, 2]
        attn_weights = attn_weights.reshape(B, Q2, n_heads * n_levels * n_points)[0] # [2 * Q, n_heads * n_levels * n_points]
        # compute the distances
        button_distances = []
        counterpart_distances = []
        for prediction in predictions:
            ref_point = refpoints[prediction.query_id] # [2]
            button_sampling_locations = sampling_locations[2 * prediction.query_id] # [n_heads * n_levels * n_points, 2]
            button_distance = torch.linalg.vector_norm(button_sampling_locations - ref_point.unsqueeze(0), dim=1, ord=2) # [n_heads * n_levels * n_points]
            counterpart_sampling_locations = sampling_locations[2 * prediction.query_id + 1] # [n_heads * n_levels * n_points, 2]
            counterpart_distance = torch.linalg.vector_norm(counterpart_sampling_locations - ref_point.unsqueeze(0), dim=1, ord=2) # [n_heads * n_levels * n_points]
            button_distances.append(button_distance)
            counterpart_distances.append(counterpart_distance)
        all_buttons_weights = attn_weights[[2 * prediction.query_id for prediction in predictions]] # [n_predictions, n_heads * n_levels * n_points]
        all_counterparts_weights = attn_weights[[2 * prediction.query_id + 1 for prediction in predictions]] # [n_predictions, n_heads * n_levels * n_points]
        button_distances = torch.stack(button_distances)
        counterpart_distances = torch.stack(counterpart_distances)
        mean_button_distance = (button_distances * all_buttons_weights).sum() / all_buttons_weights.sum()
        mean_counterpart_distance = (counterpart_distances * all_counterparts_weights).sum() / all_counterparts_weights.sum()
        return mean_button_distance.item(), mean_counterpart_distance.item()

    def _memory_attn_evaluations(self, outputs: list[tuple[Annotation, dict]]) -> dict:
        results = {}
        for layer in range(3):
            mean_button_distances = []
            mean_counterpart_distances = []
            mean_refpoint_button_distances = []
            mean_refpoint_counterpart_distances = []
            for _, output in outputs:
                mean_button_distance, mean_counterpart_distance = self._compute_image_mean_distance(output, layer=layer)
                mean_refpoint_button_distance, mean_refpoint_counterpart_distance = self._compute_refpoint_mean_distance(output, layer=layer)
                if mean_button_distance is None or mean_counterpart_distance is None:
                    continue
                mean_button_distances.append(mean_button_distance)
                mean_counterpart_distances.append(mean_counterpart_distance)
                mean_refpoint_button_distances.append(mean_refpoint_button_distance)
                mean_refpoint_counterpart_distances.append(mean_refpoint_counterpart_distance)
            results[f"layer_{layer+1}"] = {
                "mean_button_distance": sum(mean_button_distances) / len(mean_button_distances) if mean_button_distances else float("nan"),
                "mean_counterpart_distance": sum(mean_counterpart_distances) / len(mean_counterpart_distances) if mean_counterpart_distances else float("nan"),
                "mean_refpoint_button_distance": sum(mean_refpoint_button_distances) / len(mean_refpoint_button_distances) if mean_refpoint_button_distances else float("nan"),
                "mean_refpoint_counterpart_distance": sum(mean_refpoint_counterpart_distances) / len(mean_refpoint_counterpart_distances) if mean_refpoint_counterpart_distances else float("nan")
            }
        return results

    def _self_attn_single_evaluation(self, outputs):
        predictions = Prediction.from_outputs(outputs, image_id="<UNKNOWN>")
        pred_indices = torch.tensor([pred.query_id for pred in predictions if pred.confidence >= self.confidence_threshold])
        n_predictions = len(pred_indices)
        queries_attn_weights = outputs["queries_attention_weights"]
        n_levels = len(queries_attn_weights)
        results = {}
        for level in range(n_levels):
            queries_attention_maps = queries_attn_weights[level][0].detach().float().cpu()
            # rearrange the attention maps to have first all the button queries and then all the counterpart queries
            n = queries_attention_maps.shape[-1]
            indices = torch.cat([
                torch.arange(0, n, 2),
                torch.arange(1, n, 2),
            ]).to(queries_attention_maps.device)
            # average across attention heads if necessary
            if queries_attention_maps.ndim == 3:
                queries_attention_maps = queries_attention_maps.mean(dim=0)
            queries_attention_maps = (
                queries_attention_maps[indices][:, indices]
            )

            # now how much layers
            button_to_button = torch.sum(queries_attention_maps[:n // 2, :n // 2].flatten(), dim=0)
            counterpart_to_button = torch.sum(queries_attention_maps[:n // 2, n // 2:].flatten(), dim=0)
            counterpart_to_counterpart = torch.sum(queries_attention_maps[n // 2:, n // 2:].flatten(), dim=0)
            button_to_counterpart = torch.sum(queries_attention_maps[n // 2:, :n // 2].flatten(), dim=0)
            N = torch.sum(queries_attention_maps.flatten(), dim=0)
            results[f"layer_{level}_prop"] = {
                "b2b": button_to_button / N,
                "b2c": button_to_counterpart / N,
                "c2c": counterpart_to_counterpart / N,
                "c2b": counterpart_to_button / N
            }

            if n_predictions == 0 or n_predictions == n // 2:
                continue
            for name, reduction in {"sum": torch.sum, "mean": torch.mean}.items():
                layer_results = {}
                # now sum for the counterpart queries
                button_to_button = reduction(queries_attention_maps[:n // 2, :n // 2], dim=0)
                counterpart_to_button = reduction(queries_attention_maps[:n // 2, n // 2:], dim=0)
                counterpart_to_counterpart = reduction(queries_attention_maps[n // 2:, n // 2:], dim=0)
                button_to_counterpart = reduction(queries_attention_maps[n // 2:, :n // 2], dim=0)
                _, b_to_b_indices = button_to_button.topk(n_predictions, largest=True, sorted=True)
                _, c_to_b_indices = counterpart_to_button.topk(n_predictions, largest=True, sorted=True)
                _, c_to_c_indices = counterpart_to_counterpart.topk(n_predictions, largest=True, sorted=True)
                _, b_to_c_indices = button_to_counterpart.topk(n_predictions, largest=True, sorted=True)
                b_to_b_overlap = torch.isin(pred_indices, b_to_b_indices).sum().item() / n_predictions
                c_to_b_overlap = torch.isin(pred_indices, c_to_b_indices).sum().item() / n_predictions
                c_to_c_overlap = torch.isin(pred_indices, c_to_c_indices).sum().item() / n_predictions
                b_to_c_overlap = torch.isin(pred_indices, b_to_c_indices).sum().item() / n_predictions
                # adjust the results with random
                random_overlap = n_predictions / (n // 2)
                b_to_b_overlap = (b_to_b_overlap - random_overlap) / (1 - random_overlap)
                c_to_b_overlap = (c_to_b_overlap - random_overlap) / (1 - random_overlap)
                c_to_c_overlap = (c_to_c_overlap - random_overlap) / (1 - random_overlap)
                b_to_c_overlap = (b_to_c_overlap - random_overlap) / (1 - random_overlap)
                layer_results["b2b_overlap"] = b_to_b_overlap
                layer_results["c2b_overlap"] = c_to_b_overlap
                layer_results["c2c_overlap"] = c_to_c_overlap
                layer_results["b2c_overlap"] = b_to_c_overlap
                results[f"layer_{level}_{name}"] = layer_results
        return results

    def _self_attn_evaluations(self, outputs: list[tuple[Annotation, dict]]):
        results = []
        for _, output in outputs:
            single_results = self._self_attn_single_evaluation(output)
            results.append(single_results)
        results = flatten_data(results, reduce=torch.mean)
        return results

    def evaluate(self, outputs: list[tuple[Annotation, dict]]) -> dict:
        return {
            "mem_attn": self._memory_attn_evaluations(outputs),
            "self_attn": self._self_attn_evaluations(outputs)
        }


class Evaluator:
    """
    Evaluates a model on a given dataset.
    """
    def __init__(self):
        self.evaluations = {}
        self.attn_evaluations = {}

    def add_evaluation(self, name: str, evaluation: Evaluation):
        self.evaluations[name] = evaluation

    def add_attn_evaluation(self, name: str, evaluation: AttentionEvaluation):
        self.attn_evaluations[name] = evaluation

    def evaluate(self, outputs: list[tuple[Annotation, dict]]):
        # collect all pairs in a list
        all_pairs = []
        all_predictions = []
        results = {}
        # first, we need to put the predictions in the right format
        for i, (annotation, output) in enumerate(outputs):
            all_pairs.extend([PairWrapper(pair, image_id=annotation.image.url) for pair in annotation.cloth.pairs])
            predictions = Prediction.from_outputs(output, image_id=annotation.image.url)
            all_predictions.extend(predictions)
        n_evaluations = len(self.evaluations)
        start_time = time.time_ns()
        for i, (name, evaluation) in enumerate(self.evaluations.items()):
            print(f"\r\033[2K  - COMPUTING EVALUATIONS: [{i + 1:<4} / {n_evaluations}]", end="", flush=True)
            results[name] = evaluation.evaluate(all_predictions, all_pairs)
        for i, (name, evaluation) in enumerate(self.attn_evaluations.items()):
            print(f"\r\033[2K  - COMPUTING ATTENTION EVALUATIONS: [{i + 1:<4} / {len(self.attn_evaluations)}]", end="", flush=True)
            results[name] = evaluation.evaluate(outputs)
        elapsed = (time.time_ns() - start_time) / 1e9
        print(f" ({elapsed:.4f}s)")
        return results
