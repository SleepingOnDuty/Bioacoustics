# Viva Voce Q&A — Bioacoustics Project (CBSE Class 11 AI Code 843)

**Q1. Which UN Sustainable Development Goal does this project support?**  
**A:** SDG 15 (*Life on Land*), by enabling non-invasive acoustic monitoring of biodiversity and habitat soundscapes.

**Q2. Why is peak normalization turned OFF by default in `load_audio()`?**  
**A:** Peak normalization scales every clip so its loudest sample becomes 1.0. That destroys relative loudness differences, making RMS energy and background noise comparisons across habitats meaningless.

**Q3. Why must we keep BirdNET separate from our custom Scikit-learn models?**  
**A:** BirdNET is a large pretrained deep-learning model for *species-level* bird identification, whereas our Scikit-learn models are custom *soundscape-level* classifiers trained on extracted features (biological, natural environmental, human-generated). Separating them ensures scientific clarity and prevents label leakage.

**Q4. Do BirdNET detections measure population abundance?**  
**A:** No. They measure **vocal activity** (how often a species was detected calling). One bird calling ten times produces ten detections.

**Q5. How does Shannon Diversity ($H'$) work?**  
**A:** $H' = -\sum (p_i \ln p_i)$, where $p_i$ is the relative proportion of detections for species $i$. Higher $H'$ indicates more species and/or a more even distribution of detections.

**Q6. What are ADI, AEI, and BI?**  
**A:**
- **ADI (Acoustic Diversity Index):** Shannon entropy across active frequency bands.
- **AEI (Acoustic Evenness Index):** Gini coefficient measuring how unevenly energy is concentrated across frequency bands.
- **BI (Bioacoustic Index):** Area under the mean dB spectrum curve in the 2–8 kHz avian vocalization band.

**Q7. Why do we use `GroupShuffleSplit` and `GroupKFold` instead of a random split?**  
**A:** To prevent **data leakage**. If related recordings (or clips from the same source fold) appear in both training and test sets, the model appears artificially accurate without generalizing to new locations.

**Q8. How does the app treat a silent recording?**  
**A:** It flags `is_silent=True` when RMS falls below the threshold (`1e-4`), displays a warning, and avoids interpreting silence as disturbance.

**Q9. What is the difference between 50–1500 Hz and 2000–8000 Hz energy ratios?**  
**A:** Low frequencies (50–1500 Hz) commonly overlap wind, water, engines, and traffic. Higher frequencies (2000–8000 Hz) overlap many bird and insect vocalizations.

**Q10. Why do we use `tensorflow` CPU instead of `tflite-runtime` on Windows?**  
**A:** `tflite-runtime` lacks official prebuilt Windows wheels for most Python versions. Installing full `tensorflow` CPU allows `birdnetlib` to run reliably on Windows.
