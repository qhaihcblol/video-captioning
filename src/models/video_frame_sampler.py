import cv2
import numpy as np
from typing import List, Tuple
from PIL import Image


class VideoFrameSampler:
    def sample(
        self,
        video_path: str,
        num_frames: int = 8,
        size: Tuple[int, int] | None = None,
    ) -> List[Image.Image]:
        """
        Args:
            video_path: path to video file
            num_frames: number of frames to sample
            size: (width, height)

        Returns:
            List[PIL.Image] sampled frames
        """

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            cap.release()
            return []

        # Uniform sampling indices
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            success, frame = cap.read()
            if not success:
                continue

            # BGR -> RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Resize
            if size is not None:
                frame = cv2.resize(frame, size)

            frames.append(Image.fromarray(frame))

        cap.release()
        return frames

# import matplotlib.pyplot as plt

# sampler = VideoFrameSampler()

# frames = sampler.sample("dataset/video/train/video1.mp4", num_frames=8)

# plt.figure(figsize=(16, 3))

# for i, frame in enumerate(frames):
#     plt.subplot(1, len(frames), i + 1)
#     plt.imshow(frame)
#     plt.axis("off")
#     plt.title(f"F{i}")

# plt.tight_layout()
# plt.show()
