### sample 6493 (vitaldb) ground truth: normal
Q[heart_rate_category] -> answer 'normal' (P=1.00); definition: 60 <= HR <= 100 bpm
  evidence: hr median 71.0 bpm, 90% interval [69.0, 73.0]
  all options: normal=1.00, bradycardia=0.00, tachycardia=0.00
  description: A 75.0-year-old f patient. heart rate: 71 bpm (normal). SpO2: 100%.

### sample 6493 (vitaldb) ground truth: elevated
Q[blood_pressure_category] -> answer 'normal' (P=0.51); definition: SBP<120 and DBP<80
  evidence: SBP median 118 mmHg, 90% interval [92, 148]
  evidence: DBP median 68 mmHg, 90% interval [52, 88]
  all options: normal=0.51, elevated=0.20, hypertension_stage1=0.16, hypertension_stage2=0.12, hypertensive_crisis=0.00
  description: A 75.0-year-old f patient. heart rate: 71 bpm (normal). SpO2: 100%.

### sample 6493 (vitaldb) ground truth: normal
Q[spo2_category] -> answer 'normal' (P=1.00); definition: SpO2 >= 95%
  evidence: spo2 median 99.5 %, 90% interval [97.5, 99.5]
  all options: normal=1.00, abnormal=0.00
  description: A 75.0-year-old f patient. heart rate: 71 bpm (normal). SpO2: 100%.

### sample 12572 (vitaldb) ground truth: low
Q[hrv_sdnn_category] -> answer 'low' (P=0.91); definition: SDNN < 20
  evidence: sdnn median 8.2 ms, 90% interval [3.7, 22.6]
  all options: low=0.91, normal=0.09, high=0.00
  description: This finger PPG segment was recorded during surgery. The patient's heart rate is 64 bpm. Systolic blood pressure is 120 mmHg and diastolic blood pressure is 61 mmHg.

### sample 12572 (vitaldb) ground truth: low
Q[hrv_rmssd_category] -> answer 'low' (P=0.94); definition: RMSSD < 20
  evidence: rmssd median 6.5 ms, 90% interval [3.3, 20.2]
  all options: low=0.94, normal=0.06, high=0.00
  description: This finger PPG segment was recorded during surgery. The patient's heart rate is 64 bpm. Systolic blood pressure is 120 mmHg and diastolic blood pressure is 61 mmHg.
