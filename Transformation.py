import math
import cv2
import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import multiprocessing
from functools import partial


VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')

# ── Step 2 : Gaussian Blur ──
KERNEL_SIZE = (5, 5)
SIGMA = 0

# ── Step 3 : GrabCut ──
GRABCUT_MARGIN = 10
GRABCUT_ITER = 3
MORPH_KERNEL_SIZE = 15

# ── Step 4 : ROI ──
ROI_PADDING = 10
ROI_BG_COLOR = (0, 255, 0)    # green background (BGR)
ROI_RECT_COLOR = (255, 0, 0)    # blue rectangle   (BGR)
ROI_RECT_THICK = 2

# ── Step 5 : Analyze Object ──
CONTOUR_OUTER_COLOR = (255, 0, 255)   # magenta — outer contour
CONTOUR_INNER_COLOR = (255, 0, 0)     # blue    — inner contours
AXIS_COLOR = (255, 0, 255)   # magenta — main axis line
CONTOUR_THICK = 2
AXIS_THICK = 2

# ── Step 6 : Pseudolandmarks ──
LANDMARK_TOP_COLOR = (0, 165, 255)   # orange — top zone
LANDMARK_MID_COLOR = (255, 0, 0)     # blue   — middle zone
LANDMARK_BOT_COLOR = (255, 0, 255)   # magenta — bottom zone
LANDMARK_CENTER_COLOR = (0, 255, 255)   # yellow  — center of mass
LANDMARK_RADIUS = 5               # point size in pixels

# ── Multiprocessing ──
NUM_WORKERS = None            # None = all CPU cores


# ============================================================
#  STEP 1 — Original image
# ============================================================

def load_image(image_path):
    if not os.path.exists(image_path):
        print(f"[ERROR] File not found : {image_path}")
        return None

    image = cv2.imread(image_path)

    if image is None:
        print(f"[ERROR] Cannot read : {image_path}")
        return None

    return image


# ============================================================
#  STEP 2 — Gaussian Blur
# ============================================================

def apply_gaussian_blur(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, KERNEL_SIZE, SIGMA)
    return blurred


# ============================================================
#  STEP 3 — Mask
# ============================================================

def create_mask(image):
    height, width = image.shape[:2]

    # ── A : GrabCut ──
    m = GRABCUT_MARGIN
    rect = (m, m, width - 2 * m, height - 2 * m)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    grabcut_mask = np.zeros((height, width), np.uint8)

    cv2.grabCut(image, grabcut_mask, rect,
                bgd_model, fgd_model,
                GRABCUT_ITER, cv2.GC_INIT_WITH_RECT)

    # ── B : binary mask ──
    binary_mask = np.where(
        (grabcut_mask == cv2.GC_FGD) | (grabcut_mask == cv2.GC_PR_FGD),
        255, 0
    ).astype(np.uint8)

    # ── C : fill holes ──
    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)
    closed_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    # ── D : keep largest contour ──
    contours, _ = cv2.findContours(
        closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    clean_mask = np.zeros_like(closed_mask)

    if len(contours) > 0:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(clean_mask, [largest], -1, 255, cv2.FILLED)
    else:
        clean_mask = closed_mask

    return clean_mask


# ============================================================
#  STEP 4 — ROI objects
# ============================================================

def apply_roi(image, mask):
    h_img, w_img = image.shape[:2]

    # ── A : bounding box ──
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return image, None

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)

    # ── B : padding ──
    x1 = max(0,      x - ROI_PADDING)
    y1 = max(0,      y - ROI_PADDING)
    x2 = min(w_img,  x + w + ROI_PADDING)
    y2 = min(h_img,  y + h + ROI_PADDING)
    bbox = (x1, y1, x2 - x1, y2 - y1)

    # ── C : green background ──
    green_bg = np.full_like(image, ROI_BG_COLOR, dtype=np.uint8)

    # ── D : place leaf on green background ──
    leaf_only = cv2.bitwise_and(image, image, mask=mask)
    inv_mask = cv2.bitwise_not(mask)
    green_part = cv2.bitwise_and(green_bg, green_bg, mask=inv_mask)
    roi_image = cv2.add(leaf_only, green_part)

    # ── E : blue rectangle ──
    cv2.rectangle(
        roi_image, (x1, y1), (x2, y2), ROI_RECT_COLOR, ROI_RECT_THICK)

    return roi_image, bbox


# ============================================================
#  STEP 5 — Analyze Object
# ============================================================

def analyze_object(image, mask):
    analyzed_image = image.copy()

    # ── A : find outer contour only ──
    # RETR_EXTERNAL : finds only the outer contour
    # = the leaf silhouette
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return analyzed_image, {}

    # ── B : keep largest contour = the leaf ──
    outer_contour = max(contours, key=cv2.contourArea)

    # ── C : draw outer contour in magenta ──
    cv2.drawContours(analyzed_image, [outer_contour], -1,
                     CONTOUR_OUTER_COLOR, CONTOUR_THICK)

    # ── E : compute and draw main axis ──
    # fitEllipse needs at least 5 points
    if len(outer_contour) >= 5:
        ellipse = cv2.fitEllipse(outer_contour)
        center, axes, angle = ellipse

        cx, cy = int(center[0]), int(center[1])
        length = int(max(axes) / 2)
        angle_rad = math.radians(angle)

        x1 = int(cx - length * math.sin(angle_rad))
        y1 = int(cy - length * math.cos(angle_rad))
        x2 = int(cx + length * math.sin(angle_rad))
        y2 = int(cy + length * math.cos(angle_rad))

        cv2.line(analyzed_image, (x1, y1), (x2, y2),
                 AXIS_COLOR, AXIS_THICK)

    # ── F : calculate shape measurements ──
    area = cv2.countNonZero(mask)
    perimeter = cv2.arcLength(outer_contour, True)
    x, y, w, h = cv2.boundingRect(outer_contour)

    compactness = (perimeter ** 2) / area if area > 0 else 0

    measurements = {
        'area': area,
        'perimeter': round(perimeter, 2),
        'width': w,
        'height': h,
        'compactness': round(compactness, 4),
    }

    return analyzed_image, measurements


# ============================================================
#  STEP 6 — Pseudolandmarks
# ============================================================

def apply_pseudolandmarks(image, mask):
    landmark_image = image.copy()

    # ── A : find contour ──
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return landmark_image, {}

    largest = max(contours, key=cv2.contourArea)

    # ── B : center of mass using moments ──
    # moments() computes geometric moments of the contour
    # M['m00'] = area of the shape
    # cx = M['m10'] / M['m00'] = x center
    # cy = M['m01'] / M['m00'] = y center
    M = cv2.moments(largest)
    cx = int(M['m10'] / M['m00']) if M['m00'] != 0 else 0
    cy = int(M['m01'] / M['m00']) if M['m00'] != 0 else 0

    # ── C : extract all contour points sorted by Y ──
    # largest has shape (N, 1, 2) → reshape to (N, 2)
    points = largest.reshape(-1, 2)
    points = points[points[:, 1].argsort()]   # sort by Y (vertical position)

    total = len(points)

    # ── D : split into 3 vertical zones ──
    top_zone = points[:total // 3]             # upper third
    mid_zone = points[total // 3: 2 * total // 3]  # middle third
    bot_zone = points[2 * total // 3:]         # lower third

    # ── E : compute representative points per zone ──
    def zone_points(zone):

        if len(zone) == 0:
            return []
        left = zone[zone[:, 0].argmin()]    # smallest X = leftmost
        right = zone[zone[:, 0].argmax()]    # largest X  = rightmost
        median = zone[len(zone) // 2]         # middle point of the zone
        return [tuple(left), tuple(right), tuple(median)]

    top_points = zone_points(top_zone)
    mid_points = zone_points(mid_zone)
    bot_points = zone_points(bot_zone)

    # ── F : draw all points ──
    # cv2.circle draws a filled circle at each landmark position
    for pt in top_points:
        cv2.circle(landmark_image, pt, LANDMARK_RADIUS,
                   LANDMARK_TOP_COLOR, -1)

    for pt in mid_points:
        cv2.circle(landmark_image, pt, LANDMARK_RADIUS,
                   LANDMARK_MID_COLOR, -1)

    for pt in bot_points:
        cv2.circle(landmark_image, pt, LANDMARK_RADIUS,
                   LANDMARK_BOT_COLOR, -1)

    # Draw center of mass
    cv2.circle(landmark_image, (cx, cy), LANDMARK_RADIUS + 2,
               LANDMARK_CENTER_COLOR, -1)

    # Collect all landmarks in a dict
    landmarks = {
        'center': (cx, cy),
        'top_points': top_points,
        'mid_points': mid_points,
        'bot_points': bot_points,
    }

    return landmark_image, landmarks


# ============================================================
#  STEP 7 — Color Histogram
# ============================================================

def compute_color_histogram(image, mask):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_title("Figure IV.7 : Color histogram", fontsize=13)
    ax.set_xlabel("Pixel intensity")
    ax.set_ylabel("Proportion of pixels (%)")

    # Total number of leaf pixels (for normalization)
    total_pixels = cv2.countNonZero(mask)
    if total_pixels == 0:
        return fig

    # All channels to compute :
    # (source_image, channel_index, label, line_color)
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    channels = [
        # RGB channels (OpenCV BGR : B=0, G=1, R=2)
        (image,     0, 'blue',          'blue'),
        (image,     1, 'green',         'green'),
        (image,     2, 'red',           'red'),
        # HSV channels
        (hsv_image, 0, 'hue',           'purple'),
        (hsv_image, 1, 'saturation',    'cyan'),
        (hsv_image, 2, 'value',         'orange'),
        # LAB channels
        (lab_image, 0, 'lightness',     'black'),
        (lab_image, 1, 'green-magenta', 'magenta'),
        (lab_image, 2, 'blue-yellow',   'yellow'),
    ]

    for source, channel_idx, label, color in channels:

        # ── Compute histogram ──
        hist = cv2.calcHist(
            [source],        # source image
            [channel_idx],   # which channel
            mask,            # only leaf pixels
            [256],           # 256 bins
            [0, 256]         # value range
        )

        # ── Normalize to percentage ──
        # hist[i] = number of pixels with value i
        # / total_pixels × 100 = proportion in %
        hist_percent = (hist / total_pixels) * 100

        ax.plot(hist_percent, color=color, label=label, linewidth=1.2)

    ax.legend(title="color Channel", fontsize=8, title_fontsize=9)
    ax.set_xlim([0, 256])
    plt.tight_layout()

    return fig


# ============================================================
#  APPLY ALL TRANSFORMATIONS
# ============================================================

def apply_all_transformations(image):
    mask = create_mask(image)
    roi, _ = apply_roi(image, mask)
    analyzed, measures = analyze_object(image, mask)
    landmark_img, _ = apply_pseudolandmarks(image, mask)
    hist_fig = compute_color_histogram(image, mask)

    return {
        'original': image,
        'blur': apply_gaussian_blur(image),
        'mask': mask,
        'roi': roi,
        'analyze': analyzed,
        'landmarks': landmark_img,
        'histogram': hist_fig,
        'measurements': measures,
    }


# ============================================================
#  DISPLAY — single image mode
# ============================================================

def display_transformations(image_path):
    original = load_image(image_path)
    if original is None:
        return

    filename = os.path.basename(image_path)
    print(f"[INFO] Processing : {filename}")

    t = apply_all_transformations(original)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f"Transformations — {filename}", fontsize=14)

    # IV.1 : Original
    axes[0, 0].imshow(cv2.cvtColor(t['original'], cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Figure IV.1 : Original")

    # IV.2 : Gaussian Blur
    axes[0, 1].imshow(t['blur'], cmap='gray')
    axes[0, 1].set_title("Figure IV.2 : Gaussian Blur")

    # IV.3 : Mask
    axes[0, 2].imshow(t['mask'], cmap='gray')
    axes[0, 2].set_title("Figure IV.3 : Mask")

    # IV.4 : ROI
    axes[1, 0].imshow(cv2.cvtColor(t['roi'], cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title("Figure IV.4 : ROI objects")

    # IV.5 : Analyze Object
    axes[1, 1].imshow(cv2.cvtColor(t['analyze'], cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title("Figure IV.5 : Analyze Object")

    # Print measurements below the image
    m = t['measurements']
    if m:
        info = (f"Area={m['area']}px  "
                f"Perim={m['perimeter']}  "
                f"W={m['width']} H={m['height']}  "
                f"Compact={m['compactness']}")
        axes[1, 1].set_xlabel(info, fontsize=7)

    # IV.6 : Pseudolandmarks
    axes[1, 2].imshow(cv2.cvtColor(t['landmarks'], cv2.COLOR_BGR2RGB))
    axes[1, 2].set_title("Figure IV.6 : Pseudolandmarks")

    for ax in axes.flat:
        ax.axis('on')

    plt.tight_layout()

    # Show histogram in a separate figure (Figure IV.7)
    plt.show()


# ============================================================
#  SAVE — folder mode (one image worker)
# ============================================================

def save_single_image(image_path, dst_folder, mask_only=False):
    try:
        image = cv2.imread(image_path)
        if image is None:
            return 'error'

        label = os.path.basename(os.path.dirname(image_path))
        filename = os.path.basename(image_path)
        name, ext = os.path.splitext(filename)

        t = apply_all_transformations(image)

        for step_name, step_image in t.items():
            # skip measurements dict — not an image
            if step_name == 'measurements':
                continue

            # -mask flag : save only the mask step
            if mask_only and step_name != 'mask':
                continue

            out_folder = os.path.join(dst_folder, label)
            os.makedirs(out_folder, exist_ok=True)

            # histogram is a matplotlib figure — save as PNG
            if step_name == 'histogram':
                out_path = os.path.join(out_folder, f"histogram_{name}.png")
                step_image.savefig(out_path, dpi=100, bbox_inches='tight')
                plt.close(step_image)
            else:
                out_path = os.path.join(out_folder, f"{step_name}_{name}{ext}")
                cv2.imwrite(out_path, step_image)

        return 'ok'

    except Exception as e:
        return f'error: {e}'


def scan_folder(folder_path):
    image_paths = []
    for root, dirs, files in os.walk(folder_path):
        for filename in sorted(files):
            if filename.endswith(VALID_EXTENSIONS):
                image_paths.append(os.path.join(root, filename))
    return image_paths


def process_folder(src_folder, dst_folder, mask_only=False):
    image_paths = scan_folder(src_folder)

    if len(image_paths) == 0:
        print(f"[ERROR] No images found in : {src_folder}")
        return

    os.makedirs(dst_folder, exist_ok=True)

    num_cores = NUM_WORKERS or multiprocessing.cpu_count()
    print(f"[INFO] {len(image_paths)} images found")
    print(f"[INFO] CPU cores used    : {num_cores}")
    print(f"[INFO] Saving results to : {dst_folder}\n")

    worker_fn = partial(save_single_image, dst_folder=dst_folder)

    with multiprocessing.Pool(processes=num_cores) as pool:
        results = pool.map(worker_fn, image_paths)

    success = results.count('ok')
    errors = len(results) - success

    print(f"\n[DONE] {success}/{len(image_paths)} images processed")
    print(f"[DONE] {errors} errors")
    print(f"[DONE] Results saved in : {dst_folder}")


# ============================================================
#  ARGUMENT PARSER
# ============================================================

def build_parser():
    parser = argparse.ArgumentParser(
        prog='Transformation.py',
        description='Leaf image transformation pipeline',
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Examples :
  Single image (display) :
    python Transformation.py ./Apple/apple_healthy/image.JPG

  Folder (save to dst) :
    python Transformation.py -src Apple/apple_healthy/ -dst dst_directory

  Folder with mask only :
    python Transformation.py -src Apple/apple_healthy/ -dst dst_directory -mask
        """
    )

    parser.add_argument(
        'image',
        nargs='?',
        help='Path to a single image file → displays transformations'
    )

    parser.add_argument(
        '-src',
        metavar='SOURCE',
        help='Source folder containing images → processes all images'
    )

    parser.add_argument(
        '-dst',
        metavar='DESTINATION',
        default='dst_directory',
        help='Destination folder for saved results (default: dst_directory)'
    )

    parser.add_argument(
        '-mask',
        action='store_true',
        help='Save only masked images (background removed)'
    )

    return parser


# ============================================================
#  ENTRY POINT
# ============================================================

if __name__ == '__main__':

    parser = build_parser()
    args = parser.parse_args()

    # ── Single image mode ──
    if args.image:
        if not os.path.isfile(args.image):
            print(f"[ERROR] Not a valid file : {args.image}")
            sys.exit(1)
        display_transformations(args.image)

    # ── Folder mode ──
    elif args.src:
        if not os.path.isdir(args.src):
            print(f"[ERROR] Not a valid folder : {args.src}")
            sys.exit(1)
        process_folder(args.src, args.dst, mask_only=args.mask)

    # ── No argument ──
    else:
        parser.print_help()