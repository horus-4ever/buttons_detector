from .evaluate import DecoderAttentionEvaluation, Evaluator, IndividualCounterpartAllEvaluation, PairDistanceAllEvaluation, EvaluationGroup, InvisibleCounterpartDistanceAllEvaluation, IndividualButtonAllEvaluation
from model.prtr import build_model, ModelConfig
from model.utils import load_checkpoint
from model.mode import Mode
from dataformat.dataset import DatasetConfig
from train.commons import collate_fn
from torch.utils.data import DataLoader
from train.transforms import ValidationTransform
from commons.repository import branch_infos

import pprint
import argparse
from pathlib import Path
import torch


def init_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--save", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--device", type=str, required=False, default="cuda")
    parser.add_argument("--threshold", type=float, required=False, default=0.9)
    return parser


def get_evaluation_groups():
    return [
        EvaluationGroup.VISIBLE_GROUP(),
        EvaluationGroup.INVISIBLE_GROUP(),
        EvaluationGroup.FASTENED_GROUP()
    ]

def get_evaluator(threshold: float = 0.9) -> Evaluator:
    """
    Returns an evaluator with the given threshold.
    """
    evaluator = Evaluator()
    groups = get_evaluation_groups()
    for conf in [0, 20, 40, 50, 60, 70, 80, 90, 95, 99]:
        evaluator.add_evaluation(f"distance_{conf}", PairDistanceAllEvaluation(confidence_threshold=conf / 100.0, groups=groups))
    evaluator.add_evaluation("counterpart", InvisibleCounterpartDistanceAllEvaluation())
    evaluator.add_evaluation("buttons", IndividualButtonAllEvaluation())
    evaluator.add_evaluation("counterparts", IndividualCounterpartAllEvaluation())
    evaluator.add_attn_evaluation("decoder_attn", DecoderAttentionEvaluation())
    return evaluator


def compute_evaluations(model, loader, evaluator, device):
    outputs = []
    for images, padding_mask, annotations, (W, H) in loader:
        annotations = annotations[0] # batch size is 1 for evaluation
        images = images.to(device, non_blocking=True)
        padding_mask = padding_mask.to(device, non_blocking=True)
        with torch.inference_mode(True):
            output = model(images, padding_mask, Mode.DEBUG)
            del output["encoder_attn_maps"]
            del output["encoder_sampling_locations"]
            outputs.append((annotations, output))
    evaluations = evaluator.evaluate(outputs)
    return evaluations


def save_results(checkpoint, results, path):
    evaluations = checkpoint.get("new_evaluations", [{"validation": 0, "test": 0}])
    evaluations[0].update(results)
    checkpoint["new_evaluations"] = evaluations
    checkpoint["new_evaluations_git"] = branch_infos()
    torch.save(checkpoint, path)


if __name__ == "__main__":
    parser = init_parser()
    args = parser.parse_args()
    # get the arguments
    weights_path = Path(args.weights)
    dataset_path = Path(args.dataset)
    device_name = args.device
    threshold = args.threshold
    # get the device
    device = torch.device(device_name)
    print("Using device:", device)
    # load the model and its weights
    checkpoint = load_checkpoint(weights=weights_path, device=device)
    model_config = ModelConfig.from_json(checkpoint["model_configuration"])
    model = build_model(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device=device)
    model.eval()
    # get the dataset
    dataset = DatasetConfig.open(config_path=dataset_path).load()
    _, val, test = dataset.to_torch_dataset()
    val.transform = ValidationTransform(512) # type: ignore
    test.transform = ValidationTransform(512) # type: ignore
    # now evaluate a dataset based on the dataset cache it has
    evaluator = get_evaluator(threshold=threshold)
    val_loader = DataLoader(
        val,
        batch_size=1,
        shuffle=False,
        num_workers=8,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda")
    )
    test_loader = DataLoader(
        test,
        batch_size=1,
        shuffle=False,
        num_workers=8,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda")
    )

    results = {}
    results["validation"] = compute_evaluations(model, val_loader, evaluator, device)
    results["test"] = compute_evaluations(model, test_loader, evaluator, device)
    # display the results in the terminal
    # print("~~~ VALIDATION ~~~")
    # pprint.pprint(results["validation"])
# 
    # for conf in [0, 20, 40, 50, 60, 70, 80, 90, 95, 99]:
    #     print(f"  Distance Evaluation (confidence threshold: {conf}%)")
    #     pprint.pprint(results["validation"][f"distance_{conf}"]["ALL"]["F1"])
# 
    # print("\n~~~ TEST ~~~")
    # pprint.pprint(results["test"])
    # now, save or not the evaluations
    if args.save == True:
        save_results(checkpoint, results, weights_path)