"""Owner: Member A. Write this yourselves.

TODO:
1. Read a split file from splits/ (video path, label).
2. Sample 16 frames from a video with OpenCV (convert BGR to RGB).
3. Resize to 128x171, crop to 112x112 (random for train, center otherwise).
4. Scale to [0, 1], normalize with mean [0.43216, 0.394666, 0.37645]
   and std [0.22803, 0.22145, 0.216989].
5. Return a tensor of shape (3, 16, 112, 112) and the label.
"""
