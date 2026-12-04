# Edit media on a source node

Open a Media Input card and choose a local file. Its editor follows the media type. Press **Apply to source** to use the result in the workflow. **Cancel** keeps the current connection and file selection. An applied revision can be opened again and edited against its original.

| Source | How to use it |
| --- | --- |
| Image | Choose **Draw sketch** for a blank canvas or **Edit image and guides** for a photo. Paint on the image, add and name editable or protected regions, or open **Structure guide** to derive an outline. A prepared guide must have the same oriented dimensions as the original. |
| Video | Choose **Edit clip**. Scrub, step between real frame times, or select a filmstrip thumbnail. Set in and out points. Draw object boxes at correction frames or mark the object absent. Choose a hold or interpolation between anchors. Request the first frame, last frame, mask or outlines as needed. |
| Audio | Open **Edit audio** to inspect the individual channels, select a passage, or audition a named cue. The optional spectrogram shows channel one. Adjust gain, fade, silence, extract or delete a range. Add a recording as a sound layer, then set its level and placement. **Record audio** requests the browser microphone when you start recording. Listen to a take before keeping it. |

Use **Preview edit** to play the actual rendered clip or recording. The picture and sound of an imported clip stay linked by default. Silencing preserves length and later cue positions. Deleting a passage closes the gap. Playback speed and the time window only affect inspection. A sound layer's offset is relative to the edited result.

Click the waveform to seek, or drag across a channel to set both selection boundaries. You can also type the in and out times. A linked video shows its soundtrack's channels underneath the filmstrip. Sound layers support individual fades, level, solo, mute, timing locks and millisecond nudges. Placing the first sound on a silent clip creates a stereo soundtrack at 48 kHz.

Recording uses the microphone on the computer running the browser. Available inputs appear in the microphone selector and the recording meter shows the peak level. Stop releases the device before you listen to the take.

### Wire the right output

**Image** supplies the painted pixels. **Edit mask** uses white for the editable region and black for protected pixels. Protection takes priority where regions overlap. **Structure guide** is an independently rendered image. Canvas expansion adds transparent margins and a matching white border in the edit mask. Existing alpha-mask wires keep their convention.

Use the ordinary source node's typed outputs to connect a guide, mask, anchor or cue list to a compatible operation. A model's accepted inputs determine which connections can run.

For a moving object, place a box inside the selected video range. **Between anchors** offers Hold position, Interpolate positions, and **Follow motion** on installations with OpenCV. Preview the exact mask in motion. Select a reported shot change or lost match to see the first missing frame, then draw a correction in the source view. A correction or an explicit absence takes precedence at its frame. Review similar-looking objects and occlusions by eye. The local motion estimate compares pixel appearance.

For a silent guide clip, choose **Create clip from stills** on the video source. Import stills or draw frames, arrange them, and set the number of frames to hold each picture. The first picture sets the output dimensions. Subsequent images fit within that frame with padding. Preview the sequence to inspect its timing before applying it.

### Persistence and limits

Each Apply creates a new managed file and a versioned edit record under `@data/source-edits`. MoDiff retains snapshots of the original and imported layers by content hash under `@data/source-originals`. Back up both directories together with the workflow. A workflow JSON by itself refers to these files. A timed preview also creates a revision and can be reused on Apply. Cancel after preview leaves that local file available.

The editor accepts managed local files. Images are limited to 16 megapixels, waveform and frame inspection to 30 seconds per window, and microphone takes to five minutes. Video guide rendering and sound mixing also enforce decoded-media limits. Shortening a selection can bring it within those limits.

### HTTP interface

| Method and route | Operation |
| --- | --- |
| `GET /media/timeline` | Inspect a managed `file` using `track`, `start`, `span`, and `bins`. Set `details=1` for a filmstrip or a channel-one spectrogram. Times are source-relative seconds. |
| `POST /media/source-preview` | Send an image `recipe` with `version: 1` and a managed `source` identifier or null for a sketch. Returns bounded PNG previews. |
| `POST /media/source-edit` | Send `source` and an image, audio or video recipe. Returns the new managed primary file and the editable record. |
| `GET /media/source-edit?file=…` | Read the edit record for a managed primary output before reopening it. |
