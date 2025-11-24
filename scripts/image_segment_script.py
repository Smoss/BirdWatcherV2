import fire

from image_segmentation.image_segmenter import ImageSegmenter


def _main():
    fire.Fire(ImageSegmenter)


if __name__ == "__main__":
    _main()
