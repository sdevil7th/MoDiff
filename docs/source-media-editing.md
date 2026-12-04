# Edit media on a source node

Open a Media Input card and choose a local file. Its editor follows the media type. Press **Apply to source** to use the result in the workflow. **Cancel** keeps the current connection and file selection. An applied revision can be opened again and edited against its original.

Closing the editor during processing stops its source-media worker, including an active video or audio encoder. Files stay in temporary storage until the revision finishes. Cancelling a long edit releases its processing slot after cleanup.

| Source | How to use it |
| --- | --- |
| Image | Choose **Draw sketch** for a blank canvas or **Edit image and guides** for a photo. Paint on the image, add and name editable or protected regions, or choose **Create outline**. An existing guide reopens under **Structure guide**. A prepared guide must have the same oriented dimensions as the original. |
| Video | Choose **Edit clip**. Scrub, step between real frame times, or select a filmstrip thumbnail. Set in and out points. Draw object boxes at correction frames or mark the object absent. Choose a hold or interpolation between anchors. Request the first frame, last frame, mask or outlines as needed. |
| Audio | Open **Edit audio** to inspect the individual channels, select a passage, or audition a named cue. The optional spectrogram shows channel one. Adjust gain, fade, silence, extract or delete a range. Add a recording as a sound layer, then set its level and placement. **Record audio** requests the browser microphone when you start recording. Listen to a take before keeping it. |

Use **Preview edit** to play the actual rendered clip or recording. The picture and sound of an imported clip stay linked by default. Silencing preserves length and later cue positions. Deleting a passage closes the gap. Playback speed and the time window only affect inspection. A sound layer's offset is relative to the edited result.

Click the waveform to seek, or drag across a channel to set both selection boundaries. You can also type the in and out times. A linked video shows its soundtrack's channels underneath the filmstrip. Sound layers support individual fades, level, solo, mute, timing locks and millisecond nudges. Placing the first sound on a silent clip creates a stereo soundtrack at 48 kHz.

Recording uses the microphone on the computer running the browser. Available inputs appear in the microphone selector and the recording meter shows the peak level. Stop releases the device before you listen to the take.

For a precise sound edit, open **Snap a sound boundary**. Select the in or out point and search channel one for a nearby zero crossing or sound onset. The editor reports the chosen time. A quiet passage with no match keeps the original boundary. To use audio from an existing video as a source in a workflow, choose **Use the audio track** on the Detect local media card.

### Wire the right output

**Image** supplies the painted pixels. **Edit mask** uses white for the editable region and black for protected pixels. Protection takes priority where regions overlap. **Structure guide** is an independently rendered image. Canvas expansion adds transparent margins and a matching white border in the edit mask. Existing alpha-mask wires keep their convention.

Inside a region, choose **Import region mask** for an image or **Import matching mask clip** for a video. Brightness selects white areas. Alpha selects opaque areas and requires a file with transparency. The mask must match the source’s oriented dimensions. A mask clip must also match the source frame times throughout the selection. An editable backup includes every imported mask. You can add corrections and protected regions over the imported selection.

In a named image region, **Find object in a box** uses local colour boundaries to propose an outline. Drag a box including a little background. Mark foreground and background points to refine it, or paint corrections directly. Inspect the exact mask before connecting it. This tool uses ordinary image processing and requires no checkpoint.

Use the ordinary source node's typed outputs to connect a guide, mask, anchor or cue list to a compatible operation. A model's accepted inputs determine which connections can run.

In **Templates → Control & guidance → Edge-Guided Architecture**, open the workflow and find **Source Image**. Choose **Edit image and guides** to paint on the supplied edge drawing. Its **Image** output already feeds **Encode Inputs → Control Image**. To draw a new reference from scratch, choose **Draw sketch**. The **Sketch destination** starts on the sole existing image. Choose **Replace image** to use the sketch on the same wire. For a batch, the destination starts on **Add another image**. You can also replace a numbered image and keep the others in their original order.

To make an outline from a photograph, select the photo, open **Edit image and guides → Create outline**, adjust the threshold, and choose **Apply to source**. Connect **Structure guide** to **Control Image** when you want the model to use the outline. The **Image** output continues to supply the photograph. For a batch, each selected image needs its own guide before the source exposes the batch guide output.

Click the underlined **input label** on the receiving card to refine a connected mask, outline or video anchor. An empty mask or control input can also use a picture or clip already wired directly to that card. Pick a source when several qualify. Apply creates the matching connection. If other cards use the same source, choose **All connected cards**, or **Only this card** for an independent source. The latter makes a copy and moves this card’s source connections together. One Undo restores the earlier file and wires. A source inside a Block or with its own connected inputs can be edited in place.

In a recording or clip, **Split selection at playhead** creates two named ranges. Each range can be reopened and trimmed independently. For a recording, **Delete range · close gap** offers an optional crossfade between the surviving samples. Its overlap shortens the result to the nearest sample. Cues after the cut move with the sound, including the overlap. Cues inside the deleted passage drop out of the edited result. A zero-length crossfade makes a direct join.

For a moving object, draw a box or freehand outline inside the selected video range. Each object has independent edge growth and feathering. **Between anchors** offers Hold position, Interpolate positions, and **Follow motion** on installations with OpenCV. Matching shape types interpolate. Switching between a box and an outline holds the earlier shape until the new anchor. Preview the exact mask in motion. Select a reported shot change or lost match to see the first missing frame, then draw a correction in the source view. A correction or an explicit absence takes precedence at its frame. Review similar-looking objects and occlusions by eye. The local motion estimate compares pixel appearance.

Under **Clip framing**, remove margins, rotate by a quarter turn or set an output size. **Fit with padding** keeps the whole cropped picture. **Fill and crop** fills the destination. The dotted rectangle shows the retained area on the original. **Preview edit** shows the delivered framing, including masks, outlines and opening and closing frames.

For a silent guide clip, choose **Create clip from stills** on the video source. Import stills or draw frames, arrange them, and set the number of frames to hold each picture. The first picture sets the output dimensions. Subsequent images fit within that frame with padding. Preview the sequence to inspect its timing before applying it.

### Persistence and limits

Each Apply creates a managed file and versioned edit record under `@data/source-edits`. MoDiff keeps the original and imported layers by content hash under `@data/source-originals`. A timed preview also creates a revision that Apply can reuse.

To move an edited source between machines, open **Transfer source → Download editable backup** on the card. The archive includes private originals, layers, the editable recipe and the rendered outputs. Use **Restore from backup** on a compatible source card on the other machine. Existing saved workflow JSON can then resolve the same file and port identifiers. The limit per archive is 512 MiB. For larger transfers, back up both managed directories together with the workflow. To share just the rendered media, use the regular Export stage.

The editor accepts managed local files. Images are limited to 16 megapixels, waveform and frame inspection to 30 seconds per window, and microphone takes to five minutes. Video guide rendering and sound mixing also enforce decoded-media limits. Shortening a selection can bring it within those limits.

### HTTP interface

| Method and route | Operation |
| --- | --- |
| `GET /media/timeline` | Inspect a managed `file` using `track`, `start`, `span`, and `bins`. Set `details=1` for a filmstrip or a channel-one spectrogram. Times are source-relative seconds. |
| `POST /media/source-preview` | Send an image `recipe` with `version: 1` and a managed `source` identifier or null for a sketch. Returns bounded PNG previews. |
| `POST /media/source-edit` | Send `source` and an image, audio or video recipe. Returns the new managed primary file and the editable record. |
| `GET /media/source-edit?file=…` | Read the edit record for a managed primary output before reopening it. |
| `GET /media/source-backup?file=…` | Download a single editable revision, including its original media. |
| `POST /media/source-restore?kinds=image,video,audio` | Accept a raw MoDiff source ZIP, verify its contents and restore the revision for one of the specified media types. |
