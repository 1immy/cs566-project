# Five-minute presentation: video script (issue #31)

Course limit: 5 minutes per team. This script reads in about 5:00 at a relaxed pace (145 words per minute), which leaves about 7 seconds for pauses and for the visuals to change. Every number comes from `docs/findings/final-results.md` and `docs/findings/synthetic-sweep.md`.

| Section | Speaker | Words | Read time at 145 wpm | Visual |
|---|---|---:|---:|---|
| 1. The problem | Limo | 117 | 0:48 | Slide: one binary photon frame next to a 1,024-frame average; one challenge burst with visible motion. |
| 2. Alignment | Ethan | 123 | 0:51 | Slide: group-of-64 diagram; the first-reference versus last-reference comparison. |
| 3. TAA method | Adrian | 128 | 0:53 | Slide: Figure 1 from the webpage (pipeline diagram). |
| 4. Results | Jack | 147 | 1:01 | Slide: per-bin table; Figure 2 (comparison grid). |
| 5. Failure analysis | Limo | 149 | 1:02 | Slide: simulated and rendered sweep table; the motion-bin caveat. |
| 6. Takeaway | Limo | 60 | 0:25 | Slide: three bullet points; the website address and repository link. |
| **Total** | | **724** | **5:00** | |

Speaker assignments follow the project tracks (alignment: Ethan, TAA: Adrian, evaluation: Jack, data, infrastructure and the failure analysis: Limo). They are a proposal and can be swapped; the text does not depend on who reads it.

## How to record your part
1. Read only your own section or sections. Record each section as its own file and leave about one second of silence at the start and end, so the sections can be joined.
2. Speak at a natural pace and time yourself with a stopwatch. If you run more than 5 seconds over the time shown, cut a sentence rather than speed up.
3. Say numbers as written, for example "zero point eight decibels". Do not add numbers that are not in the script.
4. Quiet room, same microphone distance for every take, and no music.
5. If a sentence is wrong for what you built, say so on the issue instead of changing the meaning when you read it.

## Script

## 1. The problem (Limo, about 48 s, 117 words)

*Visual:* Slide: one binary photon frame next to a 1,024-frame average; one challenge burst with visible motion.

A single-photon camera records, for every pixel, only whether a photon arrived. One frame is almost pure noise: only about sixteen percent of pixels fire. A usable image appears only when you merge many frames; each burst here has a thousand and twenty-four.

But the scene moves during the burst, by several pixels and sometimes tens of pixels. So reconstruction is a loop: align the frames, then accumulate them.

That closely mirrors temporal anti-aliasing in real-time graphics, and graphics adds a trick: history rejection, which discards old pixels that no longer match. Our question: does history rejection help photon reconstruction, and when does it break? We tested it on simulated training scenes from the Single Photon Challenge.

## 2. Alignment (Ethan, about 51 s, 123 words)

*Visual:* Slide: group-of-64 diagram; the first-reference versus last-reference comparison.

Single binary frames are too noisy to align, so we align averages of sixty-four frames, using eight-by-eight block matching on a three-level pyramid with sub-pixel refinement. Only aligned averaging and TAA use this aligner, so their difference comes from merging.

The key decision was the reference. The ground truth shows the scene at the end of the burst, as the challenge FAQ states, and our runs confirm it. Aligning to the first group is one and a half to three decibels worse than not aligning at all. Aligning to the last group is one and a half to four and a half decibels better, depending on how the image is scaled.

So the reference frame mattered more than anything we added on top.

## 3. TAA method (Adrian, about 53 s, 128 words)

*Visual:* Slide: Figure 1 from the webpage (pipeline diagram).

For each new group, TAA first aligns it to a fixed reference group, so the new group and the running history share coordinates. It then clamps the history to the range of the surrounding three-by-three neighbourhood in the new group, which removes history that disagrees with what we now see.

It then blends the two with a confidence weight that drops when the neighbourhood disagrees, and when the pixel moved a long way.

Switch those off and we recover plain aligned averaging, so we can test each piece. Clamping alone matches alignment. On our development scene, the displacement term causes most of the SSIM loss: once alignment has compensated the motion, a large displacement no longer means a bad pixel, but the confidence still down-weights good earlier frames.

## 4. Results (Jack, about 61 s, 147 words)

*Visual:* Slide: per-bin table; Figure 2 (comparison grid).

We evaluated thirty-one challenge bursts from twenty-nine scenes, grouped by how far the scene moves: slow, medium and fast. Every method gets the same photon data and fixed intensity scaling; aligned averaging and TAA also share one aligner.

First: alignment clearly beats naive averaging, by about 0.8 decibels PSNR and 0.09 SSIM on average, and the PSNR gain grows from the slow to the fast bin.

Second: TAA does not beat alignment. In PSNR the average difference is under a tenth of a decibel, with an interval that includes zero. TAA wins on fourteen bursts and loses on seventeen. In SSIM it is clearer, and worse: TAA is lower on all thirty-one bursts, by about 0.07.

This grid shows the spread. On the bathroom, TAA removes alignment's block artifacts and gains two decibels. On the ultramodern scene everything is mostly noise, and TAA is two decibels worse.

## 5. Failure analysis (Limo, about 62 s, 149 words)

*Visual:* Slide: simulated and rendered sweep table; the motion-bin caveat.

To study speed, we built two sweeps with known motion: a simulator, and a Blender-rendered pan.

Naive averaging collapses almost at once: two pixels of drift cost it eight decibels. Alignment degrades slowly. TAA stays slightly below alignment at all but one of twelve points, and that one, at forty pixels in the simulator, did not appear in the rendered sweep, so we do not trust it.

On the challenge bursts we could not show a speed at which TAA clearly fails. Part of the reason is the measurement: for twenty-six of the thirty-one bursts our motion estimate is weak, so our fast bin means large measured motion, not a known speed.

Why does TAA lose in SSIM? Our guess is that it keeps more grain, which SSIM penalises more than PSNR. We did not test that, and a confidence based on alignment residual was planned but not evaluated.

## 6. Takeaway (Limo, about 25 s, 60 words)

*Visual:* Slide: three bullet points; the website address and repository link.

Three takeaways. The reference frame matters more than any extra trick. History rejection did not beat plain alignment, and it lowered SSIM on all thirty-one challenge bursts. And these conclusions have limits: small samples of simulated data, one intensity rule, and a motion measure we only partly trust. Code, tables, figures and our next steps are on our project webpage.

## Things to keep consistent with the webpage
- The "fast" bin means large measured drift, not a known speed (26 of the 31 motion estimates are weak).
- TAA lowers SSIM on 31 of 31 bursts, and the PSNR difference has no consistent sign.
- The residual-based confidence was planned and was not evaluated.
- The challenge data is simulated; say "challenge bursts", not "real bursts".
- Only aligned averaging and TAA use the aligner; naive averaging does not align.
- The displacement-term explanation comes from the kitchen1 component study; the 31-burst runs tested only the full methods.
