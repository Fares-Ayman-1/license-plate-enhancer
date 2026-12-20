# The enhancement techniques (all work on a grayscale uint8 image)
import cv2
import numpy as np


def hist_equalization(img):
    return cv2.equalizeHist(img)


def clahe(img, clip=2.0, grid=8):
    obj = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    return obj.apply(img)


def gamma_correction(img, gamma=0.8):
    # s = r ^ gamma   (gamma < 1 brighter, gamma > 1 darker)
    out = 255 * (img / 255.0) ** gamma
    return np.round(out).astype(np.uint8)


def retinex(img, sigma=30):
    # Single-Scale Retinex: reflectance = log(I) - log(illumination)
    # the illumination is estimated with a large Gaussian blur
    f = img.astype(np.float64) + 1
    r = np.log(f) - np.log(cv2.GaussianBlur(f, (0, 0), sigma))
    low, high = np.percentile(r, (1, 99))       # ignore extreme pixels when stretching
    r = np.clip((r - low) / max(high - low, 1e-6), 0, 1)
    return np.round(r * 255).astype(np.uint8)


def gaussian_filter(img, size=3):
    return cv2.GaussianBlur(img, (size, size), 0)


def median_filter(img, size=3):
    return cv2.medianBlur(img, size)


def unsharp_masking(img, amount=1.0, sigma=1.0):
    # sharp = image + amount * (image - smoothed image)
    smooth = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, smooth, -amount, 0)


def motion_psf(length, angle):
    # a line that models linear motion blur
    psf = np.zeros((length, length), np.float32)
    psf[length // 2, :] = 1
    center = (length // 2, length // 2)
    rotation = cv2.getRotationMatrix2D(center, angle, 1)
    psf = cv2.warpAffine(psf, rotation, (length, length))
    return psf / psf.sum()


def wiener_filter(img, length=9, angle=0, k=0.02):
    # F = conj(H) * G / (|H|^2 + K)
    pad = length
    g = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT) / 255.0
    psf = motion_psf(length, angle)
    h = np.zeros(g.shape)
    h[:psf.shape[0], :psf.shape[1]] = psf
    h = np.roll(h, (-(length // 2), -(length // 2)), axis=(0, 1))  # center the PSF
    H = np.fft.fft2(h)
    G = np.fft.fft2(g)
    f = np.real(np.fft.ifft2(np.conj(H) * G / (np.abs(H) ** 2 + k)))
    f = f[pad:-pad, pad:-pad]
    return np.round(np.clip(f, 0, 1) * 255).astype(np.uint8)
