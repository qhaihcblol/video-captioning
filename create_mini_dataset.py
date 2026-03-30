import os
import shutil

src = "/home/pyqt-hai/Datasets/MSR-VTT/videos/train"
dst = "/home/pyqt-hai/Projects/ai/video_captioning/dataset/video"

for split in ["train", "val", "test"]:
    os.makedirs(f"{dst}/{split}", exist_ok=True)

for i in range(140):

    name = f"video{i}.mp4"
    src_path = f"{src}/{name}"

    if i < 100:
        dst_path = f"{dst}/train/{name}"
    elif i < 120:
        dst_path = f"{dst}/val/{name}"
    else:
        dst_path = f"{dst}/test/{name}"

    shutil.copy(src_path, dst_path)

print("Done")
