import os
import shutil
import fire

from imagenet_processor.labels import BIRD_LABELS
from tqdm import tqdm


class ImageNetLabelSifter:
    image_net_dir: str

    def __init__(self):
        self.image_net_dir = os.getenv("IMAGE_NET_DIR")

    def _create_dirs(self, training_data_dir: str, validation_data_dir: str):
        os.makedirs(training_data_dir, exist_ok=True)
        os.makedirs(validation_data_dir, exist_ok=True)

    def sift_labels(
        self,
        training_data_dest: str = "dataset/training_data",
        validation_data_dest: str = "dataset/validation_data",
    ):
        print(self.image_net_dir)
        self._create_dirs(training_data_dest, validation_data_dest)
        train_data_source = f"{self.image_net_dir}/Data/DET/train/ILSVRC2013_train"
        train_data_dirs = os.listdir(train_data_source)
        count = len(train_data_dirs)
        for idx, train_data_dir in tqdm(enumerate(train_data_dirs), total=count):
            class_dir = "bird" if train_data_dir in BIRD_LABELS else "other"
            # Copy the train data to the appropriate class directory
            print(f"Sifting {idx} of {count}: {train_data_dir} to {class_dir}")
            os.makedirs(os.path.join(training_data_dest, class_dir), exist_ok=True)
            os.makedirs(os.path.join(validation_data_dest, class_dir), exist_ok=True)
            for idx, file in enumerate(
                os.listdir(os.path.join(train_data_source, train_data_dir))
            ):
                if idx % 10 == 0:
                    shutil.copy(
                        os.path.join(train_data_source, train_data_dir, file),
                        os.path.join(validation_data_dest, class_dir, file),
                    )
                else:
                    shutil.copy(
                        os.path.join(train_data_source, train_data_dir, file),
                        os.path.join(training_data_dest, class_dir, file),
                    )


if __name__ == "__main__":
    fire.Fire(ImageNetLabelSifter)
