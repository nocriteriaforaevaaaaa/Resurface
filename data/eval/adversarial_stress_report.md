# Phase 4: Adversarial & Cross-Lingual Misinformation Stress-Test Report

| Attack Scenario | Description | Baseline (`M2_openclip_static`) | Proposed (`M6_resurface_full`) | Improvement |
| :--- | :--- | :---: | :---: | :---: |
| **1. Cross-Lingual & Nepanglish Claims** (`n=14`) | Devanagari Nepali & Romanized Nepali (*'Aaja ... badhi/bhukampa'*) | 0.0% | **100.0%** | **+100.0%** |
| **2. Geographic OOC Spoofing** (`n=7`) | True historical date & event, but spoofed Nepal district | 0.0% | **100.0%** | **+100.0%** |
| **3. Horizontal Mirror-Flip Evasion** (`n=7`) | 100% horizontally mirrored frames (`hflip`) + crop/border | 0.0% | **85.7%** | **+85.7%** |
| **4. Hybrid AI Voiceover + Fake Overlay** (`n=7`) | Authentic historical visuals + synthetic redubbed ASR & fake OCR ticker | 0.0% | **57.1%** | **+57.1%** |
