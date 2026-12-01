from .datasetvisualizer import *


if __name__ == "__main__":
    dataset_path = Path("sim_p1.dataset copy.json")
    dataset = DatasetConfig.open(config_path=dataset_path).load()
    # training dataset is representative of the dataset so let's use it
    train_dataset = dataset.train_annotations
    plot_counterpart_kmeans(train_dataset)
    plot_buttons_distribution(train_dataset)
    plot_counterpart_size(train_dataset)
    counterpart_stats = get_counterpart_size_stats(train_dataset)
    print("counterpart Size Statistics:")
    print("Length:", len(train_dataset))
    n_pairs = np.sum([len(ann.cloth.pairs) for ann in train_dataset])
    n_fastened = np.sum([np.sum([pair.fastened for pair in ann.cloth.pairs]) for ann in train_dataset])
    n_visible = np.sum([np.sum([not pair.fastened and pair.counterpart.visible for pair in ann.cloth.pairs]) for ann in train_dataset])
    n_invisible = np.sum([np.sum([not pair.fastened and not pair.counterpart.visible for pair in ann.cloth.pairs]) for ann in train_dataset])
    print(f"Fastened: {n_fastened / n_pairs * 100:.2f}%")
    print(f"Visible: {n_visible / n_pairs * 100:.2f}%")
    print(f"Invisible: {n_invisible / n_pairs * 100:.2f}%")
    for dimension, stats in counterpart_stats.items():
        print(f"  {dimension.capitalize()}:")
        for stat, value in stats.items():
            print(f"    {stat.capitalize()}: {value}")

    button_stats = get_button_size_stats(train_dataset)
    print("\nButton Size Statistics:")
    for dimension, stats in button_stats.items():
        print(f"  {dimension.capitalize()}:")
        for stat, value in stats.items():
            print(f"    {stat.capitalize()}: {value}")