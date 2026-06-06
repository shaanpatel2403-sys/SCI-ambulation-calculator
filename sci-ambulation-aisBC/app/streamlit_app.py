import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='SCI 1-year ambulation (AIS B/C) calculator', layout='centered')

st.title('SCI 1-year home ambulation calculator')
st.caption('AIS B/C subgroup - ENGINEERED rehab-admission model (RACE-BLIND; NSCISC public 2021).')
st.caption('Race/ethnicity not used as predictors. Use only for research; external validation pending.')

@st.cache_resource
def load_artifacts():
    model = joblib.load('model.joblib')
    with open('global_calibration.json', 'r') as fh:
        cal = json.load(fh)
    return model, cal

model, cal = load_artifacts()
a = float(cal['calibration_intercept'])
b = float(cal['calibration_slope'])

def apply_calibration(p_raw, a, b):
    p_raw = np.clip(p_raw, 1e-6, 1 - 1e-6)
    lp = np.log(p_raw / (1 - p_raw))
    return 1.0 / (1.0 + np.exp(-(a + b * lp)))

st.subheader('Inputs')
age = st.number_input('Age at injury (years)', min_value=0.0, max_value=110.0, value=40.0, step=1.0)
motor_total = st.number_input('ISNCSCI Motor total (rehab admission, 0-100)', min_value=0.0, max_value=100.0, value=50.0, step=1.0)
lems = st.number_input('LEMS (L2-S1 bilateral motor sum, 0-50)', min_value=0.0, max_value=50.0, value=20.0, step=1.0)
uems = st.number_input('UEMS (C5-T1 bilateral motor sum, 0-50)', min_value=0.0, max_value=50.0, value=25.0, step=1.0)
acute_los_days = st.number_input('Acute LOS (days)', min_value=0.0, max_value=365.0, value=10.0, step=1.0)
sensory_lt = st.number_input('Light touch total (0-112)', min_value=0.0, max_value=112.0, value=70.0, step=1.0)
sensory_pp = st.number_input('Pinprick total (0-112)', min_value=0.0, max_value=112.0, value=60.0, step=1.0)

sex = st.selectbox('Sex (NSCISC code)', options=['1','2'], index=0)
etiology = st.text_input('Etiology code (ATrmEtio)', value='1')
vert_injury = st.text_input('Vertebral injury code (AVertInj)', value='1')
neuro_level = st.text_input('Neurologic level (e.g., C04, T10, L01)', value='T10')
ais = st.selectbox('AIS (restricted)', options=['B','C'], index=0)
sacral_vac = st.selectbox('Voluntary anal contraction', options=['0','1'], index=0)
sacral_dap = st.selectbox('Deep anal pressure', options=['0','1'], index=0)

row = {
    'age': age,
    'motor_total': motor_total,
    'sensory_lt': sensory_lt,
    'sensory_pp': sensory_pp,
    'lems': lems,
    'uems': uems,
    'acute_los_days': acute_los_days,
    'sex': sex,
    'etiology': etiology,
    'vert_injury': vert_injury,
    'neuro_level': neuro_level,
    'ais': ais,
    'sacral_vac': sacral_vac,
    'sacral_dap': sacral_dap
}
X = pd.DataFrame([row])

if st.button('Calculate probability'):
    p_raw = float(model.predict_proba(X)[:, 1][0])
    p_cal = float(apply_calibration(p_raw, a, b))
    st.metric('Predicted probability of walking 150 ft at 1 year', value=str(round(p_cal, 3)))
    st.caption('Raw model probability: ' + str(round(p_raw, 3)) + ' ; globally recalibrated using OOF calibration.')

st.subheader('Model details')
st.json(cal)
