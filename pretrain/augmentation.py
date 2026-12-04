from __future__ import annotations

import numpy as np
from PIL import Image
from torchvision import transforms

import albumentations as A


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class AlbumentationsWrapper:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, img):
        img_np = np.array(img)
        result = self.transform(image=img_np)
        return Image.fromarray(result["image"])


class GaussianBlur(transforms.RandomApply):
    def __init__(self, *, p: float = 0.5, radius_min: float = 0.1, radius_max: float = 2.0):
        keep_p = 1 - p
        transform = transforms.GaussianBlur(kernel_size=9, sigma=(radius_min, radius_max))
        super().__init__(transforms=[transform], p=keep_p)


class OrgAugmentationLight:
    def __init__(
        self,
        crop_size: int = 224,
        crop_scale: tuple[float, float] = (0.32, 1.0),
    ):
        self.crop_size = crop_size
        self.crop_scale = crop_scale

        self.geometric = transforms.Compose([
            transforms.RandomResizedCrop(
                crop_size,
                scale=crop_scale,
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.RandomRotation(degrees=[90, 90])], p=0.5
            ),
        ])

        self.albu = AlbumentationsWrapper(A.Compose([
            A.OneOf([
                A.ElasticTransform(alpha=120, sigma=120 * 0.06, p=1.0),
                A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0),
                A.OpticalDistortion(distort_limit=0.05, p=1.0),
            ], p=0.4),
            A.RandomGamma(gamma_limit=(70, 150), p=0.3),
            A.OneOf([
                A.GaussNoise(std_range=(0.1, 0.3), p=1.0),
                A.ISONoise(
                    color_shift=(0.01, 0.03),
                    intensity=(0.1, 0.3),
                    p=1.0,
                ),
            ], p=0.2),
            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.2),
            A.RandomBrightnessContrast(
                brightness_limit=0.15, contrast_limit=0.15, p=0.3
            ),
            A.OneOf([
                A.Defocus(radius=(3, 7), alias_blur=(0.1, 0.5), p=1.0),
                A.MotionBlur(blur_limit=(3, 11), p=1.0),
            ], p=0.2),
            A.CoarseDropout(
                num_holes_range=(1, 5),
                hole_height_range=(0.05, 0.15),
                hole_width_range=(0.05, 0.15),
                fill=0,
                p=0.3,
            ),
        ]))

        color_jittering = transforms.Compose([
            transforms.RandomApply(
                [transforms.ColorJitter(
                    brightness=0.4, contrast=0.4,
                    saturation=0.05, hue=0.0,
                )],
                p=0.8,
            ),
            transforms.RandomGrayscale(p=0.2),
        ])

        self.view1_extra = transforms.Compose([
            color_jittering,
            GaussianBlur(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        self.view2_extra = transforms.Compose([
            color_jittering,
            GaussianBlur(p=0.1),
            transforms.RandomSolarize(threshold=128, p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def _make_view(self, image: Image.Image, view_transform) -> "torch.Tensor":
        x = self.geometric(image)
        x = self.albu(x)
        x = view_transform(x)
        return x

    def __call__(self, image: Image.Image) -> tuple["torch.Tensor", "torch.Tensor"]:
        view1 = self._make_view(image, self.view1_extra)
        view2 = self._make_view(image, self.view2_extra)
        return view1, view2
