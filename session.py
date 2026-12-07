"""Ephemeral aggregate statistics and short-term box smoothing."""
from dataclasses import dataclass

@dataclass
class Session:
    started: float = 0.0
    frames: int = 0
    current: int = 0
    peak: int = 0
    total: int = 0
    elapsed: float = 0.0

    def add(self, count, now):
        self.frames += 1
        self.current = count
        self.peak = max(self.peak, count)
        self.total += count
        self.elapsed = max(0, now-self.started)

    @property
    def average(self):
        return self.total/self.frames if self.frames else 0.0

    @property
    def fps(self):
        return self.frames/self.elapsed if self.elapsed else 0.0

def iou(a,b):
    x,y,w,h = a
    X,Y,W,H = b
    overlap = max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    union = w*h+W*H-overlap
    return overlap/union if union else 0.0

def smooth_boxes(previous, current):
    remaining = list(previous)
    result = []
    for box in current:
        if remaining:
            best = max(remaining, key=lambda old: iou(old,box))
            if iou(best,box) >= .3:
                remaining.remove(best)
                box = tuple(round(.35*a+.65*b) for a,b in zip(best,box))
        result.append(box)
    return result
