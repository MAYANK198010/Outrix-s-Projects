from session import Session, smooth_boxes

def test_statistics():
    s = Session(10)
    s.add(2,11)
    s.add(4,12)
    assert (s.frames,s.current,s.peak,s.average,s.fps) == (2,4,4,3,1)

def test_smoothing():
    assert smooth_boxes([(0,0,100,100)],[(10,0,100,100)]) == [(6,0,100,100)]

def test_no_stale_boxes():
    assert smooth_boxes([(0,0,100,100)],[]) == []

def test_new_box():
    assert smooth_boxes([(0,0,10,10)],[(100,100,10,10)]) == [(100,100,10,10)]
