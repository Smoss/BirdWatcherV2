from datetime import datetime
import fire
from ultralytics.models import YOLO


class FineTuneYoloModel:
    def _fine_tune_yolo_model(
        self,
        model_file: str,
        data_path: str,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        weight_decay: float,
        device: str,
    ) -> YOLO:
        model = YOLO(model_file)
        model_name = model_file.split(".")[0]
        model.to(device)
        model.train(
            data=data_path,
            epochs=epochs,
            batch=batch_size,
            lr0=learning_rate,
            lrf=0.01,
            weight_decay=weight_decay,
            device=device,
            verbose=True,
            save=True,
            name=f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt",
            project="birdwatcherv2/training_runs",
        )
        model_save_path = f"training_runs/{model_name}_fine_tuned.pt"
        model.save(model_save_path)
        return model

    def _validate_yolo_model(self, model: YOLO, data_path: str, device: str) -> YOLO:
        model.val(data=data_path, device=device, verbose=True)
        return model

    def fine_tune_yolo_model(
        self,
        model_file: str = "yolo11n-cls.pt",
        data_path: str = "dataset",
        epochs: int = 100,
        batch_size: int = 128,
        learning_rate: float = 0.01,
        weight_decay: float = 0.0001,
        device: str = "cuda",
    ) -> YOLO:
        model = self._fine_tune_yolo_model(
            model_file,
            data_path,
            epochs,
            batch_size,
            learning_rate,
            weight_decay,
            device,
        )
        model = self._validate_yolo_model(model, data_path, device)
        return model

    def validate_yolo_model(
        self, model_file: str, data_path: str = "data.yml", device: str = "cuda"
    ) -> YOLO:
        model = YOLO(model_file)
        model.to(device)
        model = self._validate_yolo_model(model, data_path, device)
        return model


def main():
    fire.Fire(FineTuneYoloModel)


if __name__ == "__main__":
    main()
