"""
Pipeline overview v4 — all fixes applied:
  • Title bar font enlarged
  • Module box titles enlarged (fontsize 20)
  • Annotation: bigger fonts (17/15), no footer, boxes fully separated
  • Augmentation: pure [0,1] data-coord drawing, correct aspect ratio,
    tensor narrower, 30×3×224×224 below T×C×H×W and bigger
  • All panel text enlarged

U-shape flow:
  [Dual Modal] → [Frame Extract] → [Annotation Parsing]
                                          ↓
  [Aug+Tensor] ← [BBox Crop]    ← [Sliding Window]
"""
import argparse, os, random, re
import cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

# ── CJK font ──────────────────────────────────────────────────────────────────
def _detect_zh():
    want = ["SimHei","Microsoft YaHei","WenQuanYi Micro Hei",
            "Noto Sans CJK SC","PingFang SC","STHeiti"]
    have = {f.name for f in fm.fontManager.ttflist}
    for n in want:
        if n in have: return n
    return "DejaVu Sans"
ZH = _detect_zh()
plt.rcParams["font.sans-serif"] = [ZH, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ── Dataset helpers ────────────────────────────────────────────────────────────
CLASS_MAP = {
    "Rn":"Running","Fi":"Fighting","Bk":"Biking","Oc":"Object_Carrying",
    "Ou":"Object_Unattended","No":"Normal","Ob":"Biking","Oe":"Biking",
    "Om":"Object_Carrying","Ba":"Running","Bw":"Running","Sb":"Running","Sl":"Normal",
}

def parse_anomaly_info(path):
    m = {}
    with open(path,"r",encoding="utf-8",errors="ignore") as f:
        c = f.read().replace("\r","")
    for h in re.finditer(r"(tracker_\d+\.txt)\s*-\s*([A-Za-z]+)", c):
        m[h.group(1)] = h.group(2)
    return m

def parse_tracker(path):
    r = []
    with open(path,"r",encoding="utf-8",errors="ignore") as f:
        for line in f:
            p = line.strip().split()
            if len(p) >= 6:
                r.append((int(p[0]),float(p[2]),float(p[3]),float(p[4]),float(p[5])))
    return r

def find_video_dirs(root):
    out = []
    for r,_,files in os.walk(root):
        if "registered_visible.avi" in files and "resized_thermal.avi" in files:
            out.append(r)
    return sorted(out)

def choose_sample(root, cls):
    cands = []
    for vdir in find_video_dirs(root):
        ap = os.path.join(vdir,"anomaly_info.txt")
        ad = os.path.join(vdir,"annotations")
        if not os.path.exists(ap) or not os.path.isdir(ad): continue
        for tf,code in parse_anomaly_info(ap).items():
            if CLASS_MAP.get(code) != cls: continue
            tp = os.path.join(ad,tf)
            if not os.path.exists(tp): continue
            recs = parse_tracker(tp)
            if len(recs) >= 90: cands.append((vdir,tf,recs))
    if not cands: return None
    cands.sort(key=lambda x: len(x[2]), reverse=True)
    return cands[0]

def load_frame(vdir, modality, frame_id):
    fd = os.path.join(vdir, f"frames_{modality}")
    if os.path.isdir(fd):
        p = os.path.join(fd, f"{frame_id:06d}.jpg")
        if os.path.exists(p): return cv2.imread(p)
    vn = "registered_visible.avi" if modality=="visible" else "resized_thermal.avi"
    cap = cv2.VideoCapture(os.path.join(vdir,vn))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ok, frame = cap.read(); cap.release()
    return frame if ok else None

def crop_frame(frame, xtl, ytl, xbr, ybr, expand=1.0):
    h,w = frame.shape[:2]
    cx,cy = (xtl+xbr)/2,(ytl+ybr)/2
    bw,bh = (xbr-xtl)*expand,(ybr-ytl)*expand
    x1,y1 = max(0,int(cx-bw/2)),max(0,int(cy-bh/2))
    x2,y2 = min(w,int(cx+bw/2)),min(h,int(cy+bh/2))
    if x2<=x1 or y2<=y1: return None,(x1,y1,x2,y2)
    return frame[y1:y2,x1:x2],(x1,y1,x2,y2)

def bgr2rgb(img, w, h):
    return cv2.cvtColor(cv2.resize(img,(w,h)), cv2.COLOR_BGR2RGB)


# ══════════════════════════════════════════════════════════════════════════════
#  Panel functions
#  figsize=(27,15), BW≈0.295, BH=0.42  → inner axes ≈ 7.7" × 4.2"  ratio ≈ 1.83
# ══════════════════════════════════════════════════════════════════════════════
FS_LBL = 26   # labels under images (increased from 20)
FS_HDR = 25   # "Visible" / "Thermal" row headers (increased from 19)


def draw_dual_modal_panel(ax, vis, thr):
    """Draw dual-modal video frames with film strip borders"""
    IW, IH = 340, 250
    BORDER = 20  # film strip border width
    HOLE_W, HOLE_H = 12, 16  # perforation hole size
    HOLE_GAP = 8  # gap between holes
    
    GAP = 18
    PAD = 12
    LBL = 40
    
    # Total canvas size including borders
    FRAME_W = IW + 2 * BORDER
    FRAME_H = IH + 2 * BORDER
    CW = 2 * FRAME_W + GAP + 2 * PAD
    CH = FRAME_H + LBL + 14
    
    c = np.full((CH, CW, 3), 245, dtype=np.uint8)
    
    def draw_film_frame(canvas, img, x_offset):
        """Draw a single frame with film strip border"""
        # Draw dark gray border (film strip)
        cv2.rectangle(canvas, 
                     (x_offset, 10), 
                     (x_offset + FRAME_W, 10 + FRAME_H),
                     (60, 60, 60), -1)
        
        # Draw perforation holes on left side
        num_holes = (FRAME_H - HOLE_GAP) // (HOLE_H + HOLE_GAP)
        for i in range(num_holes):
            y_hole = 10 + HOLE_GAP + i * (HOLE_H + HOLE_GAP)
            cv2.rectangle(canvas,
                         (x_offset + 4, y_hole),
                         (x_offset + 4 + HOLE_W, y_hole + HOLE_H),
                         (220, 220, 220), -1)
        
        # Draw perforation holes on right side
        for i in range(num_holes):
            y_hole = 10 + HOLE_GAP + i * (HOLE_H + HOLE_GAP)
            cv2.rectangle(canvas,
                         (x_offset + FRAME_W - 4 - HOLE_W, y_hole),
                         (x_offset + FRAME_W - 4, y_hole + HOLE_H),
                         (220, 220, 220), -1)
        
        # Place the actual image in the center
        img_resized = bgr2rgb(img, IW, IH)
        img_y1 = 10 + BORDER
        img_y2 = img_y1 + IH
        img_x1 = x_offset + BORDER
        img_x2 = img_x1 + IW
        c[img_y1:img_y2, img_x1:img_x2] = img_resized
    
    # Draw visible frame
    draw_film_frame(c, vis, PAD)
    
    # Draw thermal frame
    draw_film_frame(c, thr, PAD + FRAME_W + GAP)
    
    ax.imshow(c)
    ax.axis("off")
    
    y_lbl = FRAME_H + 20
    ax.text(PAD + FRAME_W // 2, y_lbl, "Visible",
            ha="center", va="top", fontsize=28, fontname="Times New Roman", color="#1F2937")
    ax.text(PAD + FRAME_W + GAP + FRAME_W // 2, y_lbl, "Thermal",
            ha="center", va="top", fontsize=28, fontname="Times New Roman", color="#1F2937")


def draw_frame_seq_panel(ax, vis_frames, thr_frames):
    IW,IH = 140,102; GAP=10; LPAD=68; VGAP=16
    n = min(4, len(vis_frames), len(thr_frames))
    CW = LPAD + n*(IW+GAP) - GAP + 10
    CH = 2*IH + VGAP + 20
    c = np.full((CH,CW,3), 245, dtype=np.uint8)
    for i in range(n):
        x0 = LPAD + i*(IW+GAP)
        c[8:8+IH, x0:x0+IW]               = bgr2rgb(vis_frames[i],IW,IH)
        c[8+IH+VGAP:8+2*IH+VGAP, x0:x0+IW] = bgr2rgb(thr_frames[i],IW,IH)
    ax.imshow(c); ax.axis("off")
    ax.text(6, 8+IH//2,           "Vis.", ha="left",va="center",
            fontsize=27,fontname="Times New Roman",color="#1F2937")  # increased from 25
    ax.text(6, 8+IH+VGAP+IH//2,  "Thr.", ha="left",va="center",
            fontsize=27,fontname="Times New Roman",color="#1F2937")  # increased from 25


def draw_annotation_panel(ax):
    """
    Pixel-canvas 1020×500.
    Adjusted: wider boxes to contain text, shorter arrow, tighter text spacing
    """
    CW,CH = 1020,500
    c = np.full((CH,CW,3), 245, dtype=np.uint8)
    ax.imshow(c, extent=[0,CW,CH,0], aspect="auto")
    ax.axis("off")
    ax.set_xlim(0,CW); ax.set_ylim(CH,0)   # y-down

    def rbox(x1,y1,x2,y2,fc,ec,lw=2.0):
        ax.add_patch(FancyBboxPatch((x1,y1), x2-x1, y2-y1,
            boxstyle="round,pad=6", transform=ax.transData,
            lw=lw, edgecolor=ec, facecolor=fc, zorder=2))

    # Wider boxes to contain text, shorter arrow gap
    LX1,LY1,LX2,LY2 =  12,  60, 450, 440  # wider: 380→450
    RX1,RY1,RX2,RY2 = 520,  60,1008, 440  # moved left more: 540→520 for even wider right box

    rbox(LX1,LY1,LX2,LY2,"#EEF3FF","#7B93C5")
    rbox(RX1,RY1,RX2,RY2,"#EEF3FF","#7B93C5")

    # Left box - tighter spacing between words
    ax.text(LX1+14, LY1+20, "anomaly_info.txt",
            fontsize=24, weight="bold", fontname="Times New Roman",
            color="#111827", zorder=3, va="top")
    # Tighter text: use single space instead of double
    for k,row in enumerate(["tracker_1.txt - Fi",
                             "tracker_2.txt - No",
                             "tracker_3.txt - Rn"]):
        ax.text(LX1+14, LY1+80+k*90, row,
                fontsize=22, fontname="Consolas", color="#374151", zorder=3, va="top")

    # Shorter arrow between boxes
    mid_y = (LY1+LY2)//2
    ax.annotate("", xy=(RX1-4,mid_y), xytext=(LX2+4,mid_y),
                arrowprops=dict(arrowstyle="-|>",lw=2.2,
                               color="#6B7280",mutation_scale=24), zorder=4)

    # Right box - tighter spacing
    ax.text(RX1+14, RY1+20, "tracker_1.txt",
            fontsize=24, weight="bold", fontname="Times New Roman",
            color="#111827", zorder=3, va="top")
    # Tighter text: reduce spaces between numbers
    for k,row in enumerate(["0  412  168  566  472",
                             "1  414  169  568  473",
                             "2  417  170  571  475"]):
        ax.text(RX1+14, RY1+80+k*90, row,
                fontsize=22, fontname="Consolas", color="#374151", zorder=3, va="top")
    # No footer


def draw_sliding_window_panel(ax):
    ax.set_xlim(0,90); ax.set_ylim(0,1.50)  # increased from 1.32 to move axis up
    ax.set_facecolor("#F9F9F9")
    for sp in ["top","right","left"]: ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_linewidth(1.6)
    ax.spines["bottom"].set_position(('data', 0.15))  # move x-axis up
    ax.set_yticks([])
    ax.set_xticks([0,15,30,45,60,75,90])
    ax.tick_params(axis="x", labelsize=22, pad=5)
    for lab in ax.get_xticklabels(): lab.set_fontname("Times New Roman")

    # Window 1 moved up, Window 2 stays closer to x-axis
    ax.add_patch(plt.Rectangle((0, 0.85),60,0.26,color="#4E7C5F",alpha=0.90,zorder=3))  # moved up from 0.65 to 0.85
    ax.add_patch(plt.Rectangle((15,0.30),60,0.26,color="#A8C4A8",alpha=0.90,zorder=3))  # keep at 0.30
    ax.text(2,  1.17,"Window 1:  0 – 59",fontsize=22,weight="bold",  # adjusted from 0.97 to 1.17
            color="#1C4532",fontname="Times New Roman",zorder=4)
    ax.text(17, 0.62,"Window 2: 15 – 74",fontsize=22,  # keep at 0.62
            color="#2D6A4F",fontname="Times New Roman",zorder=4)
    ax.text(45, 1.48,"Stride = 15 frames",ha="center",fontsize=23,  # moved up from 1.30 to 1.48 (higher in panel)
            color="#666",fontname="Times New Roman",style="italic",zorder=4)


def draw_crop_panel(ax, vis, xtl, ytl, xbr, ybr):
    full = vis.copy()
    c1,box1 = crop_frame(vis,xtl,ytl,xbr,ybr,1.0)
    c2,box2 = crop_frame(vis,xtl,ytl,xbr,ybr,2.0)
    cv2.rectangle(full,(int(xtl),int(ytl)),(int(xbr),int(ybr)),(0,0,220),3)
    cv2.rectangle(full,(box2[0],box2[1]),(box2[2],box2[3]),(0,200,0),3)
    if c1 is None: c1=vis
    if c2 is None: c2=vis

    IH=230
    def fit(img,max_w):
        h,w=img.shape[:2]; nw=min(max_w,int(w*IH/h))
        return bgr2rgb(img,nw,IH)

    fr=fit(full,260); cr1=fit(c1,200); cr2=fit(c2,200)
    GAP=18; PAD=10; LBL=44
    CW=PAD+fr.shape[1]+GAP+cr1.shape[1]+GAP+cr2.shape[1]+PAD
    CH=IH+LBL+12
    c=np.full((CH,CW,3),245,dtype=np.uint8)
    x0=PAD; x1=x0+fr.shape[1]+GAP; x2=x1+cr1.shape[1]+GAP
    c[10:10+IH, x0:x0+fr.shape[1]]  = fr
    c[10:10+IH, x1:x1+cr1.shape[1]] = cr1
    if x2+cr2.shape[1]<=CW:
        c[10:10+IH, x2:x2+cr2.shape[1]] = cr2
    ax.imshow(c); ax.axis("off")
    ylbl=IH+24
    ax.text(x0+fr.shape[1]//2, ylbl,"BBox",   ha="center",va="top",fontsize=28,fontname="Times New Roman",color="#1F2937")  # increased from 26
    ax.text(x1+cr1.shape[1]//2,ylbl,"Crop 1×",ha="center",va="top",fontsize=28,fontname="Times New Roman",color="#1F2937")  # increased from 26
    ax.text(x2+cr2.shape[1]//2,ylbl,"Crop 2×",ha="center",va="top",fontsize=28,fontname="Times New Roman",color="#1F2937")  # increased from 26


def draw_aug_tensor_panel(ax, frames):
    """
    Pure [0,1]×[0,1] data-coordinate drawing — no pixel canvas, no coord mixing.
    Adjusted: better aspect ratios for images and tensor, larger fonts

    LEFT  [0 .. DIV]:      3 augmented thumbnails with correct 4:3 aspect
    RIGHT [ARR_END .. 1]:  3-D stacked tensor with better proportions
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    f0 = frames[0] if frames else np.zeros((300,400,3), dtype=np.uint8)
    aug_imgs   = [f0.copy(),
                  cv2.flip(f0, 1),
                  cv2.convertScaleAbs(f0, alpha=1.30, beta=30)]
    aug_labels = ["Original", "H-Flip", "Brighten"]  # changed from "Brightness"

    # ── geometry ────────────────────────────────────────────────────
    W_IN, H_IN = 7.7, 4.2      # inches (approx)
    DIV     = 0.455            # x divider aug | tensor
    ARR_END = 0.560            # x arrow tip / tensor left edge

    # Image tiles - adjusted for better 4:3 aspect ratio
    IMG_TOP = 0.88
    IMG_BOT = 0.22  # raised from 0.18 for better proportions
    IH_d    = IMG_TOP - IMG_BOT          # = 0.66 in data units
    # Calculate width for 4:3 aspect ratio
    IW_d    = IH_d * (4/3) * (H_IN/W_IN)  # proper 4:3 aspect
    GAP_d   = 0.024
    LPAD_d  = 0.015

    # Fit 3 images: recalculate if needed
    total_needed = 3*IW_d + 2*GAP_d + 2*LPAD_d
    if total_needed > DIV:
        IW_d = (DIV - 2*LPAD_d - 2*GAP_d) / 3

    for i, (img, lab) in enumerate(zip(aug_imgs, aug_labels)):
        thumb = bgr2rgb(img, 160, 120)  # 4:3 ratio
        x_l = LPAD_d + i*(IW_d + GAP_d)
        x_r = x_l + IW_d
        ax.imshow(thumb, extent=[x_l, x_r, IMG_BOT, IMG_TOP],
                  aspect="auto", zorder=5)
        ax.add_patch(Rectangle((x_l, IMG_BOT), IW_d, IH_d,
                               fill=False, edgecolor="#9CA3AF", lw=1.2, zorder=6))
        ax.text(x_l + IW_d/2, IMG_BOT - 0.06, lab,
                ha="center", va="top", fontsize=24,  # increased from 19
                fontname="Times New Roman", color="#374151", zorder=7)

    # Aug section title
    aug_cx = (3*IW_d + 2*GAP_d)/2 + LPAD_d
    ax.text(aug_cx, IMG_TOP + 0.06, "Data Augmentation",
            ha="center", va="bottom", fontsize=25, weight="bold",  # increased from 20
            fontname="Times New Roman", color="#111827", zorder=7)

    # Divider + arrow
    ax.plot([DIV, DIV], [0.04, 0.96],
            color="#CBD5E1", lw=1.5, ls="--", zorder=4)
    ax.annotate("", xy=(ARR_END, 0.52), xytext=(DIV+0.012, 0.52),
                arrowprops=dict(arrowstyle="-|>", lw=2.8,
                                color="#6B7280", mutation_scale=28), zorder=8)

    # ── 3-D tensor slab - adjusted proportions ──────────────────────
    N    = 7
    BX0  = ARR_END + 0.022
    BY0  = 0.10  # raised from 0.06
    SW   = 0.24  # wider from 0.20
    SH   = 0.64  # shorter from 0.72 - better proportions
    DX   = 0.018  # slightly more depth
    DY   = 0.016
    blues = ["#EFF6FF","#DBEAFE","#BFDBFE","#93C5FD",
             "#60A5FA","#3B82F6","#2563EB"]

    n = N - 1

    for i in range(N-1, -1, -1):
        ax.add_patch(Rectangle(
            (BX0+i*DX, BY0+i*DY), SW, SH,
            linewidth=1.0, edgecolor="#1D4ED8", facecolor=blues[i],
            zorder=10+(N-i)))

    # Top face
    ax.fill([BX0,       BX0+n*DX,       BX0+n*DX+SW, BX0+SW],
            [BY0+SH,    BY0+n*DY+SH,    BY0+n*DY+SH, BY0+SH],
            facecolor="#93C5FD", edgecolor="#1D4ED8",
            lw=1.0, alpha=0.85, zorder=20)
    # Right face
    ax.fill([BX0+SW,    BX0+n*DX+SW,    BX0+n*DX+SW, BX0+SW],
            [BY0,       BY0+n*DY,        BY0+n*DY+SH, BY0+SH],
            facecolor="#BFDBFE", edgecolor="#1D4ED8",
            lw=1.0, alpha=0.72, zorder=20)

    # Front-face text: larger fonts (swapped positions)
    fx = BX0 + SW/2
    ax.text(fx, BY0 + SH*0.32, "3×30\n×224×224",
            ha="center", va="center", fontsize=24,  # increased from 18
            color="#1E3A8A", fontname="Times New Roman", zorder=35)
    ax.text(fx, BY0 + SH*0.60, "C×T×H×W",
            ha="center", va="center", fontsize=26, weight="bold",  # increased from 20
            color="#1E3A8A", fontname="Times New Roman", zorder=35)

    # Tensor section title
    tcx = BX0 + SW/2 + (n/2)*DX
    ax.text(tcx, IMG_TOP + 0.06, "Tensor Construction",
            ha="center", va="bottom", fontsize=25, weight="bold",  # increased from 20
            fontname="Times New Roman", color="#111827", zorder=35)

    ax.set_xlim(0, 1);  ax.set_ylim(0, 1)


# ══════════════════════════════════════════════════════════════════════════════
#  Module box
# ══════════════════════════════════════════════════════════════════════════════

def add_module_box(fig, x, y, w, h, title, draw_fn, iy=0.21, ih=0.66):
    card = fig.add_axes([x, y, w, h])
    card.set_xlim(0,1); card.set_ylim(0,1); card.axis("off")
    card.add_patch(FancyBboxPatch((0,0),1,1,
        boxstyle="round,pad=0.012", lw=1.6,
        edgecolor="#BFC5CE", facecolor="#FDFCFA"))

    # Smaller title bar to avoid overlap with content
    card.add_patch(FancyBboxPatch((0.04,0.022),0.92,0.110,  # reduced height from 0.125 to 0.110
        boxstyle="round,pad=0.01", lw=1.0,
        edgecolor="#CDD2DA", facecolor="#EEF1F6"))
    card.text(0.50, 0.077, title,  # adjusted y position from 0.085 to 0.077
              ha="center", va="center",
              fontsize=34,
              color="#1F2937", fontname="Times New Roman", weight="bold")

    inner = fig.add_axes([x+0.016*w, y+iy*h, 0.968*w, ih*h])
    draw_fn(inner)
    return card


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default="./MIHAB_dataset/datasets_all")
    ap.add_argument("--output_path",
                    default=r"D:\CMDF-Net_release\CMDF-Net\tools\dataset\results\ch3_figs\pipeline_overview_v4.png")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed)

    sample = choose_sample(args.dataset_root, "Object_Carrying")
    if sample is None:
        raise RuntimeError("No suitable Object_Carrying sample found")
    vdir,_,records = sample
    mid = len(records)//2
    frame_id,xtl,ytl,xbr,ybr = records[mid]

    vis = load_frame(vdir,"visible",frame_id)
    thr = load_frame(vdir,"thermal",frame_id)
    if vis is None or thr is None:
        raise RuntimeError("Failed to load frames")

    seq_ids = np.linspace(max(0,mid-20), min(len(records)-1,mid+20), 4).astype(int)
    vis_frames, thr_frames = [], []
    for idx in seq_ids:
        fid = records[idx][0]
        vf = load_frame(vdir,"visible",fid)
        tf = load_frame(vdir,"thermal",fid)
        vis_frames.append(vf if vf is not None else vis)
        thr_frames.append(tf if tf is not None else thr)

    out_dir = os.path.dirname(args.output_path)
    if out_dir: os.makedirs(out_dir, exist_ok=True)

    # ── Figure ───────────────────────────────────────────────────────
    fig = plt.figure(figsize=(27,15), facecolor="white")

    BW      = 0.2947
    BH      = 0.420
    COL_GAP = 0.033
    TOP_Y   = 0.505
    BOT_Y   = 0.060
    XS = [0.025,
          0.025 + BW + COL_GAP,
          0.025 + 2*(BW + COL_GAP)]

    # Title banner - closer to boxes
    title_h = 0.042
    title_y = TOP_Y + BH + 0.001  # reduced from 0.003 to bring even closer
    title_x = XS[0]
    title_w = XS[2] + BW - XS[0]

    ta = fig.add_axes([title_x, title_y, title_w, title_h])
    ta.axis("off")
    ta.add_patch(FancyBboxPatch((0,0),1,1,
        boxstyle="round,pad=0.01", lw=1.0,
        edgecolor="#D8B49C", facecolor="#F2C8AF"))
    ta.text(0.50, 0.50,
            "Data Processing Pipeline",
            ha="center", va="center",
            fontsize=36,                     # increased from 32
            color="#111827", fontname="Times New Roman", weight="bold")

    # ── Top row ──────────────────────────────────────────────────────
    add_module_box(fig,XS[0],TOP_Y,BW,BH,"Dual-Modal Video",
                   lambda ax: draw_dual_modal_panel(ax,vis,thr),
                   iy=0.20, ih=0.72)

    add_module_box(fig,XS[1],TOP_Y,BW,BH,"Frame Extraction",
                   lambda ax: draw_frame_seq_panel(ax,vis_frames,thr_frames),
                   iy=0.22, ih=0.68)

    add_module_box(fig,XS[2],TOP_Y,BW,BH,"Annotation Parsing",
                   draw_annotation_panel,
                   iy=0.20, ih=0.72)

    # ── Bottom row (right → left) ────────────────────────────────────
    add_module_box(fig,XS[2],BOT_Y,BW,BH,"Sliding Window Clipping",
                   draw_sliding_window_panel,
                   iy=0.27, ih=0.55)

    add_module_box(fig,XS[1],BOT_Y,BW,BH,"BBox Crop & Expand",
                   lambda ax: draw_crop_panel(ax,vis,xtl,ytl,xbr,ybr),
                   iy=0.20, ih=0.72)

    add_module_box(fig,XS[0],BOT_Y,BW,BH,"Augmentation & Tensor",
                   lambda ax: draw_aug_tensor_panel(ax,vis_frames),
                   iy=0.20, ih=0.70)

    # ── Overlay arrows ───────────────────────────────────────────────
    ov = fig.add_axes([0,0,1,1], frame_on=False)
    ov.set_xlim(0,1); ov.set_ylim(0,1); ov.axis("off")

    MYT = TOP_Y + BH*0.52
    MYB = BOT_Y + BH*0.52
    AKW = dict(arrowstyle="simple", mutation_scale=30, lw=1.6,
               color="#5B6B8A", connectionstyle="arc3,rad=0.0")

    ov.add_patch(FancyArrowPatch((XS[0]+BW,      MYT),(XS[1],       MYT),**AKW))
    ov.add_patch(FancyArrowPatch((XS[1]+BW,      MYT),(XS[2],       MYT),**AKW))
    # Arrow pointing down to above "Stride = 15 frames" text (at y=1.48)
    # stride at y=1.48 in panel (ylim 0-1.50)
    # Panel content starts at BOT_Y+0.32*BH, height 0.50*BH
    # Arrow should stop well above stride text to avoid covering it
    stride_y_fig = BOT_Y + 0.32*BH + 0.50*BH * 1.17  # stop before reaching stride (1.48/1.50 ≈ 0.987, use 0.95 to leave gap)
    ov.add_patch(FancyArrowPatch((XS[2]+BW*0.5,  TOP_Y),(XS[2]+BW*0.5,stride_y_fig),**AKW))
    ov.add_patch(FancyArrowPatch((XS[2],          MYB),(XS[1]+BW,    MYB),**AKW))
    ov.add_patch(FancyArrowPatch((XS[1],           MYB),(XS[0]+BW,    MYB),**AKW))

    fig.savefig(args.output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved  →  {args.output_path}")


if __name__ == "__main__":
    main()