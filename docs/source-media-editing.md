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

### Image guidance tools

Open **Edit image and guides**, or choose **Draw sketch** under **Source options** for a blank canvas. Apply saves the editable draft.

| Tool | What you can do and connect |
| --- | --- |
| Draw or paint | Paint over the source or start a sketch. Shapes, fills, erasing and canvas expansion render into **Image**. |
| Create an outline | Drag the divider to compare the original and the guide. Set edge detail and open **Outline settings** for smoothing, polarity or a prepared guide. **1:1** retrieves original pixels in a window up to 768 × 512. Pan to inspect larger images. Connect **Structure guide** to a compatible control input. |
| Select a region | Mark regions for editing or protection, import a mask, or refine an object box with foreground and background points. Protection takes priority. Inspect **Edit mask** before applying it. |
| Depth map | Import grayscale depth, including 16-bit files, matching the source or expanded canvas. Adjust the range and inversion for the 8-bit relative guide. The backup keeps the original precision. **Estimate with Predict Map** opens a new Custom tab with an editable copy of the draft. Press **Run** there to save a depth PNG. Prediction reads the color channels and leaves the original transparency intact. Return to **Depth map** in the original tab and choose **Use depth result**. This shortcut checks the saved prediction and the input image hash for this session. After a reload or if the input changed, use **Choose from saved images** to select the PNG manually. |
| Pose joints | Drag joints or enter their positions. Add hand and face landmarks and mark occluded joints invisible. Import normalized MoDiff pose JSON to edit it, or import a matching pose raster. **Pose drawing** supplies the control image. **Normalized pose joints** exposes editable joint data. |
| Region prompts | Pair each editable region with text, negative text and strength. **Regional prompts and masks** exports an ordered collection with a lossless, protected mask for each prompt. **Also expose layout boxes** produces **Regional prompt boxes** for a declared Layout Conditioning input. Use each displayed region tag in the global caption. The box route consumes the bounding rectangle and description. Independently masked sampling needs a receiver with that capability. |
| References | Add the original or import up to ten images. Replace or reorder them before connecting **Ordered references** to a multi-image editor. The receiving model enforces its own limit and interpretation. |
| Combine guides | Use an outline, depth map or pose from this source, or import a prepared guide. Enable, order and set strength and sampling start/end for up to four conditions. Connect **Ordered control images**, **Control strengths**, **Control sampling starts** and **Control sampling ends** to corresponding multi-ControlNet inputs. Configure receiving ControlNet components in matching order. |

Each member of a batch needs its corresponding mask, outline, depth or pose raster before that output appears on the source. Ordered reference sets, control stacks, joint data and region descriptions belong to one source revision.

### Select by colour and edges

In **Edit image and guides → Select a region**, choose **Magic Select** and click inside the subject. You can also use it in **Region prompts**. This local tool uses OpenCV from the ordinary installation. It works on the oriented image after paint and colour inversion, before canvas expansion.

- **Edge-aware** follows connected shading. Raise **Colour tolerance** (0–255) to include a wider range. Raise **Edge sensitivity** (0–100) to stop at smaller changes between adjacent pixels. An edge with very little contrast may leak. Lower tolerance or use **Brush** for a correction.
- **Colour** tests each RGB channel against the clicked pixel. **Include disconnected areas** also selects matching colours across gaps. The default follows only horizontal and vertical neighbours. A fully transparent seed selects transparent pixels, independent of hidden RGB values.
- **Add** is the default. **Shift** adds for one click and **Alt** subtracts. **Replace** starts over on the active region. Changing the method, tolerance, sensitivity or smoothing adjusts its last Magic Select click. Earlier clicks keep their settings. Each slider drag uses one undo step.
- **Reset region** clears strokes, imported mask, object box, correction points and inversion in that region. It keeps the region's prompt, role, grow and feather settings. **Undo** restores the cleared content. Other regions, paint and source connections stay intact.
- The tint shows the active region. **Inspect exact mask** shows a scaled preview of the combined mask after protection. Selection runs on the original pixel grid. **Apply to source** saves the full-resolution mask and editable recipe. Changing a guide still requires a guide input on the receiving model.

The saved v1 image recipe uses one `magic-v1` stroke per click. Its `layer` is a region ID. A single normalized coordinate pair in `points` identifies the seed. `method` is `edge` or `colour`. Defaults are `tolerance=84`, `sensitivity=78`, `contiguous=true`, `smooth=false` and `subtract=false`. Edge-aware selection requires a connected area. Subtraction runs before region inversion. Existing `fill` and `matching` strokes keep their original behaviour.

### Pick a subject by point or name

1. In **Media Input → Edit image and guides → Select a region**, use **Magic Select** for colour and edges. Choose **Smart Object** to follow a subject across changing colours. This uses local CPU inference. **Download required models** requests the missing files through MoDiff. Refresh after the download completes.
2. Mark inside the subject, then use **Exclude point** on anything picked up by mistake. Or enter a short description in **Find by name**. Lower **Minimum confidence** to admit weaker candidates. Only the strongest matching box is used. You can combine a description with points.
3. Choose **Find object**. Check the outline before **Use selection**. **Discard** keeps your earlier pixels. **Add** combines picks, **Subtract** removes pixels and **Replace** starts over. Use a brush for fine details. Apply to save, or open a new edit workflow directly.
4. Open **Edit with a model**. **Automatic** prefers inpainting on a compatible checkpoint. Other single-image editors can change the entire image internally. MoDiff fits the result to the source dimensions and composites it over the original through **Edit mask**. Black pixels keep the source. Feathered edges blend the two images. The model may still miss the subject or produce visible seams.
5. Choose **Protect selection** to edit the surroundings, **Remove object** for an editable inpainting prompt or **Use as guidance** to allow changes outside the mask. Guidance requires a compatible input. A restoration mask keeps edited pixels during restoration, without limiting sampling. Check the new tab before pressing **Run**. Opening a workflow never starts generation.

**Region prompts** builds up to eight passes, one per nonempty edit instruction in list order. Each has its own model settings and mask snapshot. The previous composite feeds the next pass. Later passes win on overlaps. Protected areas are subtracted from each mask. Region strength applies to the separate guidance export. To change the saved region shapes together, reopen the original source and prepare the workflow again. A missing negative prompt input or extra required source calls for a different editor or manual wiring.

For video, open **Edit clip → Track a region → Mark an object to track**. Pause on a clear frame and choose **Correction shape → Magic Select** or **Smart Object**. Click, check the outline and accept it. Only the largest outer contour becomes an anchor. Check **Follow motion**, direction and **Preview edit**. Correct drifting edges or mark an absence at a cut. A typed name finds the subject on one frame. Tracking uses OpenCV and can lose a subject behind an obstruction. Connect the mask clip to a compatible video workflow.

#### Checking a model edit

For a still, check **Steps** and **Guidance** on the new workflow before
running it. A new inpainting workflow starts with the selected checkpoint's
recipe. Saved workflows keep their existing settings. If an older workflow
opened with four steps and zero guidance for Qwen Image Edit, Qwen Image
2512 or FLUX.1 Fill, reopen the source and create a fresh edit workflow.

For a small selection, inspect the mask at full size, especially reflections
and narrow gaps. A model can leave the original colour in place even when
every pixel outside the mask is preserved. If the workflow offers **Padding
Mask Crop**, try 64 pixels of context around the selection, then check the
result at the original location. Zero uses the full frame. Increasing
**Strength** can also make a more visible change at the cost of detail.

For a clip, scrub through the beginning, middle and end of **Edit mask
video**. Include frames where an object changes shape, breaks up or moves
behind another object. A track can follow its main contour while missing
pieces. Add separate regions for detached pieces. If the old colour still
shows at the boundary, increase mask growth gradually and inspect nearby
objects. A wider mask lets the model change more of the surroundings.

- For video inpainting, connect the source clip and the tracked mask to
  the matching video and mask inputs. White marks the area to change.
  A generated video can also change pixels outside that area.
- For edge guidance, connect **Edit mask video** to **Normalize Video**
  and then **Video Edge / Sketch Preprocessor**. Choose Canny and connect
  its output to the control or reference video input. Match the source
  dimensions and frame count when the model also uses a source clip.
  The model sees the outline. It can change the subject and background.
- For character replacement, the mask is only one input. Use a matching
  background with the original character removed, pose and face clips,
  and a reference image. Check their timing before running.

#### Selection contract

GET `/media/source-selection` reports the two pinned model inventories and local file presence. POST accepts the same managed source and v1 recipe as the editor plus a `selection` object. Use `method` of `edge` for a video colour pick, `object` for points, or `name` with a `phrase`. Supply up to 16 marks as `{"point":[0.32,0.5],"include":true}`. Coordinates are normalized in the source before expansion or framing. Video `time` is in source seconds. Results are a proposed PNG, or a timestamp and normalized contour of up to 256 points. No proposal is automatically saved.

The point model is [SAM 2.1 Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5) (156 MB). Name lookup also uses [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) (690 MB). The installed Transformers classes read verified local artifacts under the model lease. No remote Python or hosted inference is required. The SAM checkpoint contains video weights. The editor uses its per-frame image model.

An accepted `accepted-mask-v1` stroke references a preserved image file in the source backup. Reopening needs no inference. Video picks store `contour` on a key and `matchOutline` on its region. Small unique patches can follow a near-identical local translation, otherwise the ordinary optical flow applies. POST `/media/source-edit` with `prepareSelection` set to `mask` or `regions` requires visible pixels and returns `selectionSize` for wiring the composite. `protectSelection` inverts the combined selection before protected areas are subtracted.

For FLUX.3 reference edits, use **Select a region → Edit with a model** with the matching runtime active. You can add several picks to one mask. Keep the source image connected to both the image encoder and the background of **Composite with Mask**. Its **Edit mask** controls which pixels survive from the resized model output. Keep **Preview** connected to that composite. This route supports a single combined selection. Separate prompts per region require a different graph.

For strict edits the Studio WebP preview of Composite with Mask uses lossless encoding. For external delivery use PNG to retain the exact protected pixels. JPEG and lossy WebP exports can change them. Compare the saved output with the painted source at full resolution. A mask limits the area that can change. The edit model, prompt and strength determine how much changes there.

Subject selection runs the detector and segmenter in sequence on CPU. The preflight reserves 3 GiB of available memory plus 64 bytes per source pixel for the projection. If there is too little memory, try a smaller image or the ordinary colour selector.

### Wire the right output

**Image** supplies the painted pixels. **Edit mask** uses white for the editable region and black for protected pixels. Protection takes priority where regions overlap. **Structure guide** is an independently rendered image. Canvas expansion adds transparent margins and a matching white border in the edit mask. Existing alpha-mask wires keep their convention.

Inside a region, choose **Import region mask** for an image or **Import matching mask clip** for a video. Brightness selects white areas. Alpha selects opaque areas and requires a file with transparency. The mask must match the source’s oriented dimensions. A mask clip must also match the source frame times throughout the selection. An editable backup includes every imported mask. You can add corrections and protected regions over the imported selection.

In a named image region, **Find object in a box** uses local colour boundaries to propose an outline. Drag a box including a little background. Mark foreground and background points to refine it, or paint corrections directly. Inspect the exact mask before connecting it. This tool uses ordinary image processing and requires no checkpoint.

Use the ordinary source node's typed outputs to connect a guide, mask, anchor or cue list to a compatible operation. A model's accepted inputs determine which connections can run.

In the editor, **Apply to** lists compatible inputs on cards already connected to this source. Leave **Keep on this source** selected to save the edit without changing a wire. Selecting **Replace wire to** names the affected card and input. Apply changes the source revision and the selected connections together, so one Undo restores both. If an input already belongs to another source, connect the new guide manually. For example, the stock Wan Animate workflow starts with independent face and body sources.

In **Templates → Control & guidance → Edge-Guided Architecture**, open the workflow and find **Source Image**. Choose **Edit image and guides** to paint on the supplied edge drawing. Its **Image** output already feeds **Encode Inputs → Control Image**. To draw a new reference from scratch, choose **Draw sketch**. The **Sketch destination** starts on the sole existing image. Choose **Replace image** to use the sketch on the same wire. For a batch, the destination starts on **Add another image**. You can also replace a numbered image and keep the others in their original order.

To make an outline from a photograph, select the photo, open **Edit image and guides → Create outline**, adjust the threshold, and choose **Apply to source**. Connect **Structure guide** to **Control Image** when you want the model to use the outline. The **Image** output continues to supply the photograph. For a batch, each selected image needs its own guide before the source exposes the batch guide output.

Click the underlined **input label** on the receiving card to refine a connected mask, outline or video anchor. An empty mask or control input can also use a picture or clip already wired directly to that card. Pick a source when several qualify. Apply creates the matching connection. If other cards use the same source, choose **All connected cards**, or **Only this card** for an independent source. The latter makes a copy and moves this card’s source connections together. One Undo restores the earlier file and wires. A source inside a Block or with its own connected inputs can be edited in place.

In a recording or clip, **Split selection at playhead** creates two named ranges. Each range can be reopened and trimmed independently. For a recording, **Delete range · close gap** offers an optional crossfade between the surviving samples. Its overlap shortens the result to the nearest sample. Cues after the cut move with the sound, including the overlap. Cues inside the deleted passage drop out of the edited result. A zero-length crossfade makes a direct join.

For a moving object, draw a box or freehand outline inside the selected video range. Each object has independent edge growth and feathering. **Between anchors** offers Hold position, Interpolate positions, and **Follow motion**. Ordinary backend installation includes OpenCV for tracking. Matching shape types interpolate. Switching between a box and an outline holds the earlier shape until the new anchor. Preview the exact mask in motion. Select a reported shot change or lost match to see the first missing frame, then draw a correction in the source view. A correction or an explicit absence takes precedence at its frame. Review similar-looking objects and occlusions by eye. The local motion estimate compares pixel appearance.

Under **Clip framing**, remove margins, rotate by a quarter turn or set an output size. **Fit with padding** keeps the whole cropped picture. **Fill and crop** fills the destination. The dotted rectangle shows the retained area on the original. **Preview edit** shows the delivered framing, including masks, outlines and opening and closing frames.

For a silent guide clip, choose **Create clip from stills** on the video source. Import stills or draw frames, arrange them, and set the number of frames to hold each picture. The first picture sets the output dimensions. Subsequent images fit within that frame with padding. Preview the sequence to inspect its timing before applying it.

### Video guidance

- **Reference frames.** Scrub to a picture and choose **Mark this frame**. Preview lists the extracted images and their actual edited timestamps. Wire **Ordered reference frames** and **Reference times (seconds)** to **Reference Images** and **Reference times (seconds)** on the LTX-2.5 Full ordered-reference task. Its receiver snaps times to its own frame rate and temporal compression grid. It rejects duplicate positions and out-of-shot references. Disconnect the times to use the saved manual positions. A maximum of 16 references can be saved per source.
- **Track a region.** Mark the object, then choose forward, backward or both directions. The tracker follows the clip’s pixels using optical flow. Both directions uses the nearer correction. Inspect the mask in Preview, jump to any reported loss or cut, and draw a correction or mark the object absent. Backward tracking uses a bounded 256 MiB temporary working set. **Edit mask video** can supply the mask in the Wan VACE video-inpainting workflow.
- **Pose and face.** Choose **Mark performer on this frame**, fit the 18 body joints to one person, and position the two corners of the face crop. Scrub to another frame to add a correction. Preview renders a colored body guide and close-ups from the actual video, interpolating between authored keys at the original presentation times. You can also import a prepared body-pose clip and face clip. The editor checks their frame times against the source. In Wan Animate supply its character reference separately. The replacement task also takes a background and mask. Automatic detection from raw footage still needs a reviewed pose and face estimator. [Diffusers Wan Animate inputs](https://huggingface.co/docs/diffusers/api/pipelines/wan)
- **Camera movement and subject path.** Choose a movement or place points on the actual picture at different times. Adjust coordinates with the numeric fields or focus the overlay and use the arrow keys. A moving frame outline or crosshair previews the interpolated plan. Apply emits **Shot plan** with normalized coordinates on the original image and both source and trimmed times. No current generation task consumes these authored movements. **Clip framing** separately crops or resizes the actual video.
- **Driving speech.** Import a recording, select its passage, set its position in the source and choose **Audition with picture**. The editor saves the recording by content hash and places its timing in **Shot plan**. The audition mutes the original sound temporarily. Generating a lip-synchronized performance requires a compatible model. For a finished soundtrack use the audio layer controls.

### Persistence and limits

Preview and Apply wait for source files and recorded takes to finish importing. If an import fails, retry it or choose to keep the current draft. Closing the editor cancels the pending import and preserves the last applied source.

Each Apply creates a managed file and versioned edit record under `@data/source-edits`. MoDiff keeps the original and imported layers by content hash under `@data/source-originals`. A timed preview also creates a revision that Apply can reuse.

To move an edited source between machines, open **Transfer source → Download editable backup** on the card. The archive includes private originals, layers, the editable recipe and the rendered outputs. Use **Restore from backup** on a compatible source card on the other machine. Existing saved workflow JSON can then resolve the same file and port identifiers. The limit per archive is 512 MiB. For larger transfers, back up both managed directories together with the workflow. To share just the rendered media, use the regular Export stage.

The editor accepts managed local files. Images are limited to 16 megapixels, waveform and frame inspection to 30 seconds per window, and microphone takes to five minutes. Video guide rendering and sound mixing also enforce decoded-media limits. Shortening a selection can bring it within those limits.

### HTTP interface

| Method and route | Operation |
| --- | --- |
| `GET /media/timeline` | Inspect a managed `file` using `track`, `start`, `span`, and `bins`. Set `details=1` for a filmstrip or a channel-one spectrogram. Times are source-relative seconds. |
| `POST /media/source-preview` | Send an image `recipe` with `version: 1` and a managed `source` identifier or null for a sketch. An optional `activeRegion` ID adds a preview-only `views.selection` before protection. Returns bounded PNG previews. |
| `POST /media/source-edit` | Send `source` and an image, audio or video recipe. Returns the new managed primary file and the editable record. |
| `GET /media/source-edit?file=…` | Read the edit record for a managed primary output before reopening it. |
| `GET /media/source-backup?file=…` | Download a single editable revision, including its original media. |
| `POST /media/source-restore?kinds=image,video,audio` | Accept a raw MoDiff source ZIP, verify its contents and restore the revision for one of the specified media types. |

## Choosing a destination

Opening an existing revision restores the selected tool. For a new edit, MoDiff
uses the source's connections to suggest a tool when the role is unambiguous.
The backend declares which single-purpose checkpoints consume outlines or depth.
A typed image socket alone cannot determine that role. Selecting a tool leaves
the wiring intact. Choose **Apply to** to connect an additional output.

For a compatible direct edit, enable **Restore unchanged areas** and match the
first reference size. In the source editor, select a region and choose **Keep
edit mask**. White keeps edited pixels during restoration. Black permits
automatic change detection. The model can still paint anywhere during sampling.
A mask already supplied by another source stays connected. Execution records
include the applied size choice, active restoration settings and mask pixel
hash when available. Scene layouts record the digest of the normalized caption
elements actually appended to the prompt.
