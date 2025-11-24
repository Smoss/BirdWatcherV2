from typing import Any


from datetime import datetime
from PIL import Image
from ultralytics import SAM, YOLO
from ultralytics.engine.results import Boxes
from ultralytics.models.sam.predict import Results
import os

base_output_path = "annotated_images"


class ImageSegmenter:
    """
    Class for segmenting images using the SAM model.
    It can run both on a set of images or continuously on a video stream.
    """

    sam_model: SAM
    yolo_model: YOLO

    def __init__(self):
        self.sam_model = SAM("sam2.1_b.pt")
        self.sam_model.to("cuda")
        self.yolo_model = YOLO("yolo11n-cls.pt")
        self.yolo_model.to("cuda")

    def _segment_image(self, image: Image.Image) -> list[Results]:
        results = self.sam_model(image)
        return results

    def segment_image(self, path: str) -> list[Results]:
        image = Image.open(path)
        results = self._segment_image(image)
        output_folder_name = (
            f"{base_output_path}/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        os.makedirs(output_folder_name, exist_ok=True)
        for result in results:
            result.save(f"{output_folder_name}/masked_image.png")
            print(result.names)
        return results

    def box_image(self, path: str) -> list[Results]:
        image = Image.open(path)
        results = self.yolo_model(image)
        output_folder_name = (
            f"{base_output_path}/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        os.makedirs(output_folder_name, exist_ok=True)
        for result in results:
            result.save(f"{output_folder_name}/boxed_image.png")
            print(result.names)
        return results

    def segment_and_classify_image(self, path: str) -> None:
        image = Image.open(path)
        results = self._segment_image(image)
        output_folder_name = (
            f"{base_output_path}/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        os.makedirs(output_folder_name, exist_ok=True)
        for result in results:
            result.save(f"{output_folder_name}/segmented_image.png")
            cropped_images_folder_name = f"{output_folder_name}/cropped_images"
            os.makedirs(cropped_images_folder_name, exist_ok=True)
            if result.boxes is None or len(result.boxes) == 0:
                continue
            assert result.boxes is not None
            for idx_0, box in enumerate[Boxes](result.boxes):
                bounding_boxes = box.xyxy
                for idx_1, bounding_box_raw in enumerate(bounding_boxes):
                    # Convert the cuda tensor to a numpy array
                    bounding_box = bounding_box_raw.cpu().numpy()
                    # Expand the bounding box by 10%
                    bounding_box = (
                        bounding_box[0] - bounding_box[0] * 0.1,
                        bounding_box[1] - bounding_box[1] * 0.1,
                        bounding_box[2] + bounding_box[2] * 0.1,
                        bounding_box[3] + bounding_box[3] * 0.1,
                    )
                    bounding_box = (
                        max(0, bounding_box[0]),
                        max(0, bounding_box[1]),
                        min(image.width, bounding_box[2]),
                        min(image.height, bounding_box[3]),
                    )
                    cropped_image = image.crop(
                        (
                            bounding_box[0],
                            bounding_box[1],
                            bounding_box[2],
                            bounding_box[3],
                        )
                    )
                    classification_results = self.yolo_model.predict(
                        cropped_image, conf=0.25
                    )
                    if (
                        classification_results is None
                        or len(classification_results) == 0
                    ):
                        continue
                    assert classification_results is not None
                    for idx_2, classification_result in enumerate(
                        classification_results
                    ):
                        # Print the top 5 predictions
                        print("--------------------------------")
                        print(
                            f"Top 5 predictions for bounding box {idx_0}, {idx_1}, {idx_2}:"
                        )
                        if classification_result.probs is None:
                            continue
                        assert classification_result.probs is not None
                        top5_predictions = classification_result.probs.top5
                        top5_confidences = classification_result.probs.top5conf
                        for prediction, confidence in zip(
                            top5_predictions, top5_confidences
                        ):
                            name = classification_result.names[prediction]
                            print(f"  {name}: {confidence:.2f}")

                        classification_result.save(
                            f"{cropped_images_folder_name}/cropped_image_{idx_0}_{idx_1}_{idx_2}.png"
                        )
