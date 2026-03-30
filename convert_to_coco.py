import json

input_file = "/home/pyqt-hai/Datasets/MSR-VTT/annotations/Train_Captions.json"

train_out = "train_captions.json"
val_out = "val_captions.json"
test_out = "test_captions.json"

with open(input_file, "r") as f:
    data = json.load(f)


def build_split(start, end, output_file):

    videos = []
    annotations = []
    seen = set()

    for vid_num in range(start, end):

        vid = f"video{vid_num}"

        key = str(vid_num)

        if key not in data:
            continue

        if vid not in seen:
            videos.append({"id": vid, "file": f"{vid}.mp4"})
            seen.add(vid)

        for item in data[key]:
            annotations.append({"video_id": vid, "caption": item["caption"]})

    result = {"videos": videos, "annotations": annotations}

    with open(output_file, "w") as f:
        json.dump(result, f, indent=2)

    print(output_file, "videos:", len(videos), "captions:", len(annotations))


# train 0-99
build_split(0, 100, train_out)

# val 100-119
build_split(100, 120, val_out)

# test 120-139
build_split(120, 140, test_out)
