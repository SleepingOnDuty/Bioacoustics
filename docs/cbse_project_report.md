CBSE Class 11 – Artificial Intelligence (Code 843)
Capstone Project: Bioacoustics

SDG Alignment: United Nations Sustainable Development Goal 15 – Life on Land

1. Problem Scoping (4Ws Canvas)
Who?

This project is designed for students, citizen scientists, school eco-clubs, and wildlife researchers who are interested in studying local biodiversity and environmental noise.

What?

The project aims to develop a software tool that can analyse environmental audio recordings and provide useful information about the surrounding ecosystem. It can identify bird sounds, estimate bird vocal activity, calculate ecoacoustic indices (ADI, AEI, and BI), analyse background noise, and classify sounds into three categories: biological, natural environmental, and human-generated.

Where?

The tool can be used in different environments, such as school campuses, urban parks, wetlands, residential areas, and forests. Users can upload recordings collected from these locations for analysis.

Why?

Listening to hours of environmental recordings manually can be time-consuming and difficult. It is also possible to miss important sounds during manual analysis. This project aims to make the process faster and more organised with the help of Artificial Intelligence.

By analysing environmental sounds, the project can help people understand local biodiversity, observe changes in natural habitats, and support wildlife conservation. This directly contributes to SDG 15 – Life on Land.

2. Data Acquisition

The project uses three different sources or levels of audio data.

Layer 1: User Audio Recordings

Users can upload their own environmental audio recordings in WAV, MP3, FLAC, or OGG formats. The application can also support live microphone input using Streamlit's st.audio_input feature.

Layer 2: Pretrained Bird Identification

For identifying bird species, the project uses the pretrained BirdNET model through the birdnetlib library.

This allows the application to detect and identify bird calls without requiring us to train a separate bird identification model from scratch. This pretrained inference system is kept separate from the custom machine learning models.

Layer 3: Custom Machine Learning Dataset

For environmental sound classification, the project uses the ESC-50 environmental sound dataset.

A preparation script, scripts/prepare_esc50.py, organises the dataset into three main categories:

Biological: Birds, insects, frogs, and other animal sounds.
Natural Environmental: Rain, wind, waves, flowing water, thunder, and fire.
Human-Generated: Traffic, engines, sirens, human speech, and machinery.

This prepared dataset is then used to train and evaluate the custom machine learning models.

3. Data Exploration and Feature Engineering

Before analysing the recordings, the application extracts different audio features. These features help us understand the characteristics of each recording and provide useful information for machine learning.

A. Time-Domain Features

These features help us study how sound changes over time.

Waveform Plot: Shows how the audio signal changes with time.
Overall RMS: Measures the average energy or loudness of the recording.
Background RMS: Estimates the background sound level using the 10th percentile of signal levels.
Dynamic Range: Measures the difference between louder and quieter parts of the recording in decibels.
Zero-Crossing Rate (ZCR): Measures how frequently the audio signal crosses the zero-amplitude line.
B. Frequency-Domain Features

These features help us understand the different frequencies present in a recording.

Mel Spectrogram: Displays how the frequency content of sound changes over time.
Spectral Centroid: Indicates the centre of gravity of the sound spectrum and is often related to perceived brightness.
Spectral Bandwidth: Measures how widely the sound frequencies are spread.
Spectral Rolloff: Represents the frequency below which a selected percentage of the signal's spectral energy is concentrated.
Frequency Energy Ratios: Compares low-frequency energy (50–1500 Hz) with high-frequency energy (2000–8000 Hz).
C. Cepstral Features

The application extracts 13 Mel-Frequency Cepstral Coefficients (MFCCs).

Both the mean and standard deviation of these coefficients are calculated to capture important characteristics of the audio recordings.

D. Ecoacoustic Indices

To study the acoustic diversity of an environment, the project calculates three important indices:

Acoustic Diversity Index (ADI): Helps measure how evenly acoustic activity is distributed across different frequency bands.
Acoustic Evenness Index (AEI): Measures the evenness of sound distribution across frequency bands.
Bioacoustic Index (BI): Estimates the amount of biological acoustic activity within a recording, particularly in relevant frequency ranges.
E. Biodiversity Metrics

The project also calculates biodiversity-related measurements using the bird species detections.

Species Richness (S): The number of different bird species detected.
Shannon Diversity Index (H'): Measures species diversity by considering both the number of species and their relative detection proportions.

H' = -Σ(pᵢ ln pᵢ)

Shannon Evenness (J'): Measures how evenly the detected activity is distributed among the identified species.

J' = H' / ln(S)

These measurements help us study the diversity of detected bird activity. However, they should not be treated as direct measurements of actual wildlife population size.

4. Machine Learning Modelling

The project uses three separate machine learning models developed with the Scikit-learn library. All three models are trained to classify environmental recordings into biological, natural environmental, and human-generated sound categories.

A. Random Forest Classifier
Uses 200 decision trees.
Uses class_weight="balanced" to help handle differences in the number of samples in each class.
Combines the predictions of multiple decision trees to produce a final classification.
B. Support Vector Machine (SVM)
Uses an RBF (Radial Basis Function) kernel.
Uses StandardScaler to standardise the extracted audio features.
Finds suitable decision boundaries to separate the three sound categories.
C. Logistic Regression
Uses StandardScaler for feature standardisation.
Learns relationships between audio features and sound categories.
Provides a simple and interpretable classification approach.
Prevention of Data Leakage

To make the model evaluation more reliable, the project uses group-based data splitting.

GroupShuffleSplit separates training and testing data based on their original recording groups.
GroupKFold is used for cross-validation.

This ensures that recordings belonging to the same original source group are not randomly distributed between training and testing sets. It helps reduce data leakage and gives a more realistic idea of how the models may perform on unseen recordings.

5. Model Evaluation

After training, all three machine learning models are evaluated using different performance measures.

The following metrics are used:

Accuracy: Measures the overall percentage of correct predictions.
Weighted Precision: Measures how accurately the model predicts each class, taking class size into account.
Weighted Recall: Measures how many actual samples are correctly identified, with class-wise weighting.
Weighted F1-Score: Combines precision and recall into a single performance measure.
Confusion Matrix: Shows the correct and incorrect predictions made by the model for each category.
Classification Report: Provides a detailed performance summary for all three classes.
Cross-Validation Results: Displays the mean and standard deviation of model performance across the training folds.

The confusion matrix is visualised using Plotly to make the results easier to understand.

These evaluation methods help compare the three models and identify which one performs better on the prepared dataset.

6. Deployment – Streamlit Dashboard

The complete project is deployed through an interactive nine-page Streamlit application (app.py).

The dashboard is divided into the following sections:

Home: Introduces the project, its purpose, and its connection to SDG 15.
Audio Analysis: Allows users to upload recordings and explore their waveforms, spectrograms, and extracted audio features.
Bird Identification: Uses BirdNET to detect and identify bird species from audio recordings.
Biodiversity Analysis: Displays species detections and calculates biodiversity-related metrics.
Noise Analysis: Examines background noise and other sound characteristics to understand environmental sound levels.
Model Training: Allows users to train and compare the three custom machine learning models.
Model Evaluation & Prediction: Displays model performance and allows users to classify environmental recordings.
Environment Comparison: Helps compare audio recordings collected from different environments.
Environmental Report: Generates downloadable environmental analysis reports in CSV and PDF formats.

The dashboard makes the project easier to use because users do not need to work directly with Python scripts or complex machine learning code to explore their recordings.

7. Scientific Limitations and Ethical Considerations

Although the project can provide useful information about environmental sounds, its results must be understood carefully.

A. Bird Vocal Activity Is Not the Same as Population Size

A single bird may call repeatedly and generate many detections. This does not necessarily mean that a large number of birds are present. Therefore, vocal activity should not be confused with actual population abundance.

B. Silence Does Not Mean Environmental Disturbance

A recording with very little sound does not automatically indicate an unhealthy environment. Some species are naturally quiet, and certain animals may simply not be vocalising during the recording period.

For this reason, the application explicitly flags silent recordings instead of automatically treating them as signs of ecological damage.

C. Background Noise Can Affect Results

Sounds such as wind, rain, traffic, and machinery can interfere with bird detection and acoustic measurements. Such background noise may affect the accuracy of BirdNET predictions and the values of ADI, AEI, and BI.

D. Limitations of AI Models

BirdNET may not recognise every bird species, especially in regions where its training data has limited coverage.

Similarly, the custom machine learning models depend on the quality, diversity, and balance of the ESC-50 dataset. Different microphones and recording conditions can also affect their predictions.

E. Privacy and Ethical Use

Environmental audio recordings must be collected responsibly.

Recording conversations or other identifiable human sounds without permission can violate people's privacy and may be illegal. Users should avoid recording people without their informed consent and should focus on collecting natural environmental sounds, such as birds, insects, wind, and rainfall.

The project is intended for educational and conservation purposes and should be used in a way that respects both wildlife and human privacy.

Conclusion

Through this project, I aim to explore how Artificial Intelligence can be used to understand the sounds of our natural surroundings. By combining audio processing, pretrained bird identification, machine learning, and ecoacoustic analysis, Bioacoustics provides a way to study environmental sound recordings and observe patterns in biological activity.

The project also demonstrates how AI can be used for a meaningful real-world purpose rather than just making predictions. It encourages the use of technology to understand nature, spread awareness about biodiversity, and support the conservation of life on land.

Overall, Bioacoustics connects Artificial Intelligence with environmental protection and contributes towards the vision of SDG 15 – Life on Land.
