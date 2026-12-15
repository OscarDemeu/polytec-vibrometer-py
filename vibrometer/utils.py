#################################################################
# utils.py
# utilities
# @author : Oscar DEMEULENAERE
#
# CHANGELOG
# 2025-05-20 : first version
# 
#################################################################

from scipy.ndimage import affine_transform
import numpy as np

# Amplitude and phase
def get_ampl_phase(P):
    """Get the amplitude and phase of a complex field."""
    p = np.abs(P)
    # add the zero mask because otherwise the phase can non-sensibly
    # change between 0 and pi in the middle of a 0-amplitude region (because of +/- 0 issues)
    # which makes plots more confusing. for more details, see docs for numpy.atan2()
    phi = np.angle(P) * (p != 0)

    return p, phi

# Geometry
def rotate_image(image, extent, angle):
    """Rotate the image around its center, with the same shape and extent.

    Parts of the image that leave the extent are lost, and empty corners are filled with NaN.

    Args:
        image (np.ndarray): 2D image array.
        extent (tuple): coordinates of the first and last pixels (x_min, x_max, y_min, y_max)
        angle (float): angle to rotate the image [degrees] 

    Returns:
        rotated_image (np.ndarray): Rotated image.
        extent (tuple): Extent of the rotated image (x_min, x_max, y_min, y_max), same as the input
    """
    ny, nx = image.shape
    x_min, x_max, y_min, y_max = extent
    dx = (x_max - x_min) / (nx - 1)
    dy = (y_max - y_min) / (ny - 1)

    # rotation in physical coordinates, converted to pixels (dx and dy can be different)
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)
    matrix = np.array([[c, s * dx / dy],
                       [-s * dy / dx, c]])
    center = (np.array([ny, nx]) - 1) / 2
    rotated_image = affine_transform(image, matrix, offset=center - matrix @ center, order=1, cval=np.nan)
    return rotated_image, tuple(extent)

def crop_nan_edges(image, extent):
    """Crop the image to remove NaN edges and update the extent.

    Args:
        image (np.ndarray): 2D image array.
        extent (tuple): (x_min, x_max, y_min, y_max)

    Returns:
        cropped_image (np.ndarray): Cropped image.
        cropped_extent (tuple): Updated extent (x_min, x_max, y_min, y_max)
    """
    # Find rows and columns that are all nan
    isnan = np.isnan(image)
    if np.iscomplexobj(image):
        isnan = np.isnan(image.real) | np.isnan(image.imag)
    valid_rows = ~np.all(isnan, axis=1)
    valid_cols = ~np.all(isnan, axis=0)
    # Crop image
    cropped_image = image[valid_rows][:, valid_cols]
    # Update extent
    x_min, x_max, y_min, y_max = extent
    ny, nx = image.shape
    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    x_cropped = x[valid_cols]
    y_cropped = y[valid_rows]
    cropped_extent = (x_cropped[0], x_cropped[-1], y_cropped[0], y_cropped[-1])
    return cropped_image, cropped_extent

def crop_image_by_pixels(image, extent, n_pixels_left=0, n_pixels_right=0, n_pixels_top=0, n_pixels_bottom=0):
    """
    Crop the image by specified number of pixels from each side and update the extent accordingly.

    Parameters:
        image (np.ndarray): 2D image array.
        extent (tuple): (x_min, x_max, y_min, y_max)
        n_pixels_left (int): Number of pixels to crop from the left.
        n_pixels_right (int): Number of pixels to crop from the right.
        n_pixels_top (int): Number of pixels to crop from the top.
        n_pixels_bottom (int): Number of pixels to crop from the bottom.

    Returns:
        cropped_image (np.ndarray): Cropped image.
        cropped_extent (tuple): Updated extent (x_min, x_max, y_min, y_max)
    """
    ny, nx = image.shape
    x_min, x_max, y_min, y_max = extent

    # Calculate new indices
    row_start = n_pixels_bottom
    row_end = ny - n_pixels_top
    col_start = n_pixels_left
    col_end = nx - n_pixels_right

    cropped_image = image[row_start:row_end, col_start:col_end]

    # Calculate new extent
    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    new_x_min = x[col_start]
    new_x_max = x[col_end - 1]
    new_y_min = y[row_start]
    new_y_max = y[row_end - 1]
    cropped_extent = (new_x_min, new_x_max, new_y_min, new_y_max)

    return cropped_image, cropped_extent