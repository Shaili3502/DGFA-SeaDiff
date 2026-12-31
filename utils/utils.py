import os
import torch
import numpy as np
from PIL import Image, ImageFilter
from torchvision.transforms import ToTensor


def my_save_image(name, image_np, output_path=""):
    if not os.path.exists(output_path):
        os.mkdir(output_path)
        
    p = np_to_pil(image_np)
    p.save(output_path + "{}".format(name))


def pil_to_np(img_PIL, with_transpose=True):
    """
    Converts image in PIL format to np.array.

    From W x H x C [0...255] to C x W x H [0..1]
    """
    ar = np.array(img_PIL)
    if len(ar.shape) == 3 and ar.shape[-1] == 4:
        ar = ar[:, :, :3]
        # this is alpha channel
    if with_transpose:
        if len(ar.shape) == 3:
            ar = ar.transpose(2, 0, 1)
        else:
            ar = ar[None, ...]

    return ar.astype(np.float32) / 255.


def np_to_pil(img_np):
    """
    Converts image in np.array format to PIL image.

    From C x W x H [0..1] to  W x H x C [0...255]
    :param img_np:
    :return:
    """
    ar = np.clip(img_np * 255, 0, 255).astype(np.uint8)

    if img_np.shape[0] == 1:
        ar = ar[0]
    else:
        assert img_np.shape[0] == 3, img_np.shape
        ar = ar.transpose(1, 2, 0)

    return Image.fromarray(ar)


def np_to_torch(img_np):
    """
    Converts image in numpy.array to torch.Tensor.

    From C x W x H [0..1] to  C x W x H [0..1]

    :param img_np:
    :return:
    """
    return torch.from_numpy(img_np)[None, :]


def torch_to_np(img_var):
    """
    Converts an image in torch.Tensor format to np.array.

    From 1 x C x W x H [0..1] to  C x W x H [0..1]
    :param img_var:
    :return:
    """
    return img_var.detach().cpu().numpy()


def quantize(img, rgb_range):
    pixel_range = 255 / rgb_range
    return img.mul(pixel_range).clamp(0, 255).round().div(pixel_range)


def get_A(x):
    """Legacy exact ambient-light estimate (CPU PIL Gaussian blur).

    Kept for reproduction. WARNING: slow inside training loops (Tensor ->
    NumPy -> PIL -> Tensor per image). Prefer `get_A_fast` / batch
    `estimate_atm_light_fast` for training; both agree up to blur-kernel
    details (global low-frequency content).
    """
    x_np = np.clip(torch_to_np(x), 0, 1)
    x_pil = np_to_pil(x_np)
    h, w = x_pil.size
    windows = (h + w) / 2
    A = x_pil.filter(ImageFilter.GaussianBlur(windows))
    A = ToTensor()(A)
    return A


def get_A_fast(x: torch.Tensor, kernel: int = 31) -> torch.Tensor:
    """Tensor-only ambient-light approximation for a single (C,H,W) image.

    Stays on x.device, no CPU round-trip. Used in hot loops; see
    model/physics.py::estimate_atm_light_fast for the batched version.
    """
    if x.dim() == 3:
        xb = x.unsqueeze(0)
        squeeze = True
    else:
        xb = x
        squeeze = False
    pad = kernel // 2
    xb = torch.nn.functional.pad(xb, (pad, pad, pad, pad), mode="replicate")
    out = torch.nn.functional.avg_pool2d(xb, kernel, stride=1)
    return out.squeeze(0) if squeeze else out