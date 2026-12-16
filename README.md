# Red-Light Detection for an Underwater Robot (RobotX 2026, Task 2)

An OpenCV pipeline that decides whether an underwater scene contains a **red** light. It was built to prototype the colour-detection subsystem of an Uncrewed Underwater Vehicle (UUV) for **Mission Task 2 of the Maritime RobotX Challenge 2026**. In that task, the vehicle follows a pipe and tags red lights with a magnetic probe, and it must ignore green ones.

ANU ENGN2300 (Systems Approaches for Design), S1 2026, team ROW8. I owned **Subsystem S2: Colour Detection and Magnetic Tagging**.

![Success and failure cases](figure_1_composite.png)

*(a) Red light detected under medium turbidity, 1,542 px. (b) A small, distant red light under heavy turbidity is missed: it falls below the 400 px area threshold.*

## Results

20 synthetic test images: 6 easy, 8 medium, 6 hard.

| Metric | Result |
| --- | --- |
| Accuracy | **90.0%** (TP 6, TN 12, FP 0, FN 2) |
| Precision | **100%** — never flagged a non-red light |
| Recall | 75% — missed 2 of 8 red lights |
| Amber "near-red" decoy | Correctly rejected |
| Partly blocked red light | Correctly detected |

**Why precision matters most here:** a false positive fires the tagger at the wrong light and can waste the only tagging attempt. A false negative can be recovered by approaching again. So the pipeline fails in the safer direction.

**Against the design criterion:** the team target (DC9) was at least 95% accuracy. The prototype reached 90% on synthetic images. Because the test set has no camera motion, current or real light absorption, I treat 90% as an upper bound, not a pass.

## How it works

1. Convert the frame from BGR to **HSV**, which separates colour (hue) from brightness, so lighting changes matter less.
2. Mask red with **two hue ranges**, H 0–8 and H 165–179, because red wraps around both ends of the hue circle. Saturation must be at least 150 and value at least 130, which rejects washed-out and amber light.
3. **Clean up** with a morphological opening, then a closing, using a 3×3 elliptical kernel. This removes speckle noise and fills small holes.
4. **Find contours** and keep the largest blob of at least **400 px**. Anything smaller is treated as noise.
5. Output red / no red plus a bounding box, then score each image against ground truth.

## What the prototype taught the design

- **Detection range sets a navigation requirement.** For a 5 mm LED and a 60° field of view at 640 px, 400 px corresponds to about 0.8–1.0 m. I proposed a new derived criterion (DC9b): navigation must bring the vehicle within 1 m before colour detection runs. This loosens the acoustic subsystem's precision requirement and adds a vision-range handoff to the traversal algorithm.
- **The best-scoring concept wasn't the one I prototyped.** My weighted evaluation matrix ranked an RGB colour sensor (TCS34725) first, scoring 0.850, because it uses about 100× less power than a camera on a Raspberry Pi. That beat the camera concepts at 0.694 and 0.701. I prototyped the camera concept anyway, because the sensor's performance is already documented in its datasheet. The camera's accuracy was the real unknown. My recommendation was to carry both into pool testing.
- **Tagger:** a solenoid plunger with a magnet tip scored 0.832, with a servo arm close behind at 0.816. Both winners held up under ±20% changes to the criterion weights.

## Run it

```bash
pip install -r requirements.txt
python3 generate_images.py   # writes test_images/ and ground_truth.csv
python3 detect_red.py        # prints the metrics, writes annotated_output/ and results.csv
python3 make_figure.py       # rebuilds figure_1_composite.png
```

The generator uses a fixed random seed, so a fresh run reproduces the results above.

## Limitations and next steps

- Synthetic images only. The next step is a tank test with real red and green LEDs in water clouded with milk, sweeping distance against turbidity to check the 1 m detection envelope.
- Compare the TCS34725 sensor against this pipeline on the same scenes, and measure the power draw of each.
- Build the tagger in hardware: colour sensor plus solenoid on a microcontroller, logging reaction time.

## Credits

Team ROW8: the acoustic, traversal and propulsion subsystems were designed by my teammates and are not included here. The first version of this prototype's code was written with an AI assistant (Claude), as disclosed in my report. I ran and debugged it and tightened the colour and area thresholds after the first run gave an unrealistic 100%. The concept generation, screening, weighted evaluation, test analysis and detection-range calculation are my own work.
