import pytest

from app.commands import parse, words_to_number


def one(text):
    acts = parse(text)
    assert len(acts) == 1, acts
    return acts[0]


@pytest.mark.parametrize("words,value", [
    ("two twenty four", 224), ("one seventy six", 176), ("forty five", 45),
    ("one oh five", 105), ("two hundred twenty four", 224),
    ("two hundred and twenty four", 224), ("seventy", 70), ("nineteen", 19),
    ("two two four", 224), ("one thousand", 1000),
])
def test_words_to_number(words, value):
    assert words_to_number(words.split()) == value


@pytest.mark.parametrize("text", [
    "Enhance 224 to 176.", "enhance two twenty-four to one seventy-six",
    "Enhance 224 2 176", "enhance 224-176", "Enhance 224, 176",
    "Enhanced 224 to 176", "zoom in on 224 176", "enhance 224 by 176",
    "Enhance two hundred twenty four to one hundred seventy six",
])
def test_enhance_coords(text):
    assert one(text) == {"action": "enhance", "x": 224, "y": 176}


def test_plain_enhance():
    assert one("Enhance.") == {"action": "enhance"}


@pytest.mark.parametrize("text,dx,dy,amount", [
    ("Track 45 right.", 1, 0, 45), ("track forty-five left", -1, 0, 45),
    ("Truck 30 up", 0, -1, 30), ("pan down 12", 0, 1, 12),
    ("track right", 1, 0, None), ("go left", -1, 0, None),
])
def test_track(text, dx, dy, amount):
    assert one(text) == {"action": "track", "dx": dx, "dy": dy, "amount": amount}


@pytest.mark.parametrize("text,action", [
    ("Stop.", "stop"), ("Hold it", "stop"), ("Pull back.", "pull_back"),
    ("zoom out", "pull_back"), ("Wait a minute. Go back.", "back"),
    ("Give me a hard copy right there.", "hardcopy"), ("print", "hardcopy"),
    ("full frame", "reset"),
])
def test_simple(text, action):
    acts = parse(text)
    assert acts and all(a["action"] == action for a in acts), acts


@pytest.mark.parametrize("text,on", [
    ("Compare.", None), ("before and after", None), ("Show me the original", True),
    ("before", True), ("after", False), ("back to AI", False),
])
def test_compare(text, on):
    assert one(text) == {"action": "compare", "on": on}


def test_center():
    assert one("center on 300 410") == {"action": "center", "x": 300, "y": 410}
    assert one("go to 300 410") == {"action": "center", "x": 300, "y": 410}
    assert one("300 to 410") == {"action": "center", "x": 300, "y": 410}


def test_multiple():
    acts = parse("Track 45 right. Stop. Enhance 34 to 36.")
    assert [a["action"] for a in acts] == ["track", "stop", "enhance"]
    acts = parse("track 45 right, stop")
    assert [a["action"] for a in acts] == ["track", "stop"]
    acts = parse("pull back then track 20 left")
    assert [a["action"] for a in acts] == ["pull_back", "track"]


def test_unknown():
    assert one("make me a sandwich")["action"] == "unknown"
    assert parse("") == []


@pytest.mark.parametrize("text", ["Find the face.", "find face", "Is there a face?", "Who's that?"])
def test_find_face(text):
    assert one(text) == {"action": "find_face"}


@pytest.mark.parametrize("text", ["Look through the mirror.", "unwarp the mirror", "Flatten the mirror",
                                  "mirror view", "Unwarp."])
def test_mirror(text):
    assert one(text) == {"action": "mirror"}


@pytest.mark.parametrize("text,x,y", [
    ("enhance thirty and forty", 30, 40),
    ("enhance two twenty four and one seventy six", 224, 176),
    ("enhance two hundred and twenty and fifty", 220, 50),
    ("enhance 500 to 1,200", 500, 1200),
    ("enhance 1,000 to 500", 1000, 500),
    ("enhance 1,000, 1,200", 1000, 1200),
    ("enhance 224,176", 224, 176),
])
def test_coordinates_with_and_or_thousands_comma(text, x, y):
    assert one(text) == {"action": "enhance", "x": x, "y": y}


@pytest.mark.parametrize("text", ["Wait a minute, go back.", "Wait a minute. Go back.", "wait a second go back", "wait a minute"])
def test_wait_a_minute_goes_back_once(text):
    assert parse(text) == [{"action": "back"}]
