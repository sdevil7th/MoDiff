"""One pixel geometry for the clip, edit masks, outlines and opening/closing anchors."""

from dataclasses import dataclass

from PIL import Image

from modiff.source_image_edit import number


@dataclass(frozen=True)
class ClipFraming:
    source: tuple
    crop: tuple
    turns: int
    scaled: tuple
    size: tuple
    offset: tuple

    def filters(self):
        x, y, w, h = self.crop
        result = [f"crop={w}:{h}:{x}:{y}:exact=1"]
        if self.turns == 2:
            result.extend(["hflip", "vflip"])
        elif self.turns:
            result.append("transpose=clock" if self.turns == 1 else "transpose=cclock")
        w, h = self.scaled
        result.append(f"scale={w}:{h}:flags=lanczos")
        x, y = self.offset
        ow, oh = self.size
        if self.size != self.scaled:
            if x < 0 or y < 0:
                result.append(f"crop={ow}:{oh}:{-x}:{-y}:exact=1")
            else:
                result.append(f"pad={ow}:{oh}:{x}:{y}:black")
        return ",".join(["format=yuv444p", *result, "setsar=1"])

    def mask(self, source):
        x, y, w, h = self.crop
        mask = source.crop((x, y, x + w, y + h))
        if self.turns:
            mask = mask.transpose(
                (Image.Transpose.ROTATE_270, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_90)[self.turns - 1]
            )
        mask = mask.resize(self.scaled, Image.Resampling.NEAREST)
        output = Image.new("L", self.size)
        output.paste(mask, self.offset)
        return output


def clip_framing(settings, size):
    if settings is None:
        return None
    if not isinstance(settings, dict):
        raise ValueError("Invalid clip framing settings.")
    w, h = size
    l, r, t, b = (
        round(side * number(settings.get(k, 0), 0, 99) / 100)
        for k, side in (("left", w), ("right", w), ("top", h), ("bottom", h))
    )
    cw, ch = w - l - r, h - t - b
    rotation = settings.get("rotation", 0)
    if min(cw, ch) < 2 or type(rotation) is not int or rotation not in (0, 90, 180, 270):
        raise ValueError("Leave at least two pixels per side and select a quarter-turn rotation.")
    turns = rotation // 90
    rw, rh = (ch, cw) if turns % 2 else (cw, ch)
    ow, oh = settings.get("width", rw), settings.get("height", rh)
    if any(type(v) is not int or v < 2 or v > 16384 for v in (ow, oh)) or ow * oh > 16_000_000:
        raise ValueError("Choose clip dimensions from 2 to 16384 pixels and at most 16 megapixels.")
    fit = settings.get("fit", "contain")
    if fit not in ("contain", "cover"):
        raise ValueError("Choose Fit with padding or Fill and crop.")
    scale = (min if fit == "contain" else max)(ow / rw, oh / rh)
    sw, sh = max(1, round(rw * scale)), max(1, round(rh * scale))
    if sw * sh > 32_000_000 or max(sw, sh) > 32768:
        raise ValueError("This scale would exceed the clip editor's intermediate size limit.")
    return ClipFraming((w, h), (l, t, cw, ch), turns, (sw, sh), (ow, oh), ((ow - sw) // 2, (oh - sh) // 2))
