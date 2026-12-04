"""
Feature engineering for vacancy response prediction.
Extracts and transforms features from raw vacancy data.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any
import logging

logger = logging.getLogger(__name__)


def parse_datetime(dt_val) -> pd.Timestamp:
    """Parse datetime string/object to pandas Timestamp (timezone-naive)."""
    if pd.isna(dt_val) or dt_val is None:
        return pd.NaT

    if isinstance(dt_val, (int, float)):
        ts = pd.Timestamp(dt_val, unit='s')
        return ts.tz_localize(None) if ts.tz is not None else ts

    if isinstance(dt_val, dict) and '$' in dt_val:
        dt_val = dt_val['$']

    if isinstance(dt_val, str):
        try:
            ts = pd.Timestamp(dt_val)
            return ts.tz_localize(None) if ts.tz is not None else ts
        except:
            return pd.NaT

    # Handle datetime objects (already parsed by pymongo)
    if hasattr(dt_val, 'tzinfo'):
        ts = pd.Timestamp(dt_val)
        return ts.tz_localize(None) if ts.tz is not None else ts

    return pd.NaT


def extract_compensation_features(comp) -> Dict[str, Any]:
    """Extract features from compensation object."""
    features = {
        'salary_from': np.nan, 'salary_to': np.nan, 'salary_currency': 'KZT',
        'salary_gross': False, 'salary_mode': 'MONTH', 'salary_frequency': 'MONTHLY',
        'has_salary': 0
    }

    if comp is None or not isinstance(comp, dict):
        return features

    if 'noCompensation' in comp:
        return features

    features['salary_from'] = comp.get('from', np.nan)
    features['salary_to'] = comp.get('to', np.nan)
    features['salary_currency'] = comp.get('currencyCode', 'KZT')
    features['salary_gross'] = comp.get('gross', False)
    features['salary_mode'] = comp.get('mode', 'MONTH')
    features['salary_frequency'] = comp.get('frequency', 'MONTHLY')
    features['has_salary'] = 1 if (not pd.isna(features['salary_from']) or not pd.isna(features['salary_to'])) else 0

    return features


def extract_area_features(area) -> Dict[str, Any]:
    """Extract features from area object."""
    features = {'area_id': -1, 'area_name': 'unknown', 'area_path': ''}

    if area is None or not isinstance(area, dict):
        return features

    features['area_id'] = area.get('@id', -1)
    features['area_name'] = area.get('name', 'unknown')
    features['area_path'] = area.get('path', '')

    return features


def extract_company_features(company) -> Dict[str, Any]:
    """Extract features from company object."""
    features = {
        'company_id': -1, 'company_name': 'unknown', 'company_trusted': False,
        'company_category': 'unknown', 'company_country_id': -1,
        'company_site_url': '', 'company_accredited_it': False,
        'company_org_form_id': -1
    }

    if company is None or not isinstance(company, dict):
        return features

    features['company_id'] = company.get('id', -1)
    features['company_name'] = company.get('name', 'unknown')
    features['company_trusted'] = company.get('@trusted', False)
    features['company_category'] = company.get('@category', 'unknown')
    features['company_country_id'] = company.get('@countryId', -1)
    features['company_site_url'] = company.get('companySiteUrl', '')
    features['company_accredited_it'] = company.get('accreditedITEmployer', False)
    features['company_org_form_id'] = company.get('employerOrganizationFormId', -1)

    return features


def extract_professional_roles(roles) -> Dict[str, Any]:
    """Extract professional role features."""
    features = {'professional_role_ids': []}

    if roles is None or not isinstance(roles, list):
        return features

    for role_obj in roles:
        if isinstance(role_obj, dict) and 'professionalRoleId' in role_obj:
            role_ids = role_obj['professionalRoleId']
            if isinstance(role_ids, list):
                features['professional_role_ids'].extend(role_ids)

    features['primary_role_id'] = features['professional_role_ids'][0] if features['professional_role_ids'] else -1
    features['num_roles'] = len(features['professional_role_ids'])

    return features


def extract_work_formats(wf) -> Dict[str, Any]:
    """Extract work format features."""
    features = {'work_formats': []}

    if wf is None or not isinstance(wf, list):
        return features

    for fmt_obj in wf:
        if isinstance(fmt_obj, dict) and 'workFormatsElement' in fmt_obj:
            formats = fmt_obj['workFormatsElement']
            if isinstance(formats, list):
                features['work_formats'].extend(formats)

    features['is_remote'] = 1 if 'REMOTE' in features['work_formats'] else 0
    features['is_on_site'] = 1 if 'ON_SITE' in features['work_formats'] else 0
    features['is_field_work'] = 1 if 'FIELD_WORK' in features['work_formats'] else 0

    return features


def extract_schedule_features(wf) -> Dict[str, Any]:
    """Extract work schedule features."""
    features = {'work_schedules': []}

    if wf is None or not isinstance(wf, list):
        return features

    for fmt_obj in wf:
        if isinstance(fmt_obj, dict) and 'workScheduleByDaysElement' in fmt_obj:
            schedules = fmt_obj['workScheduleByDaysElement']
            if isinstance(schedules, list):
                features['work_schedules'].extend(schedules)

    schedule_map = {
        'FIVE_ON_TWO_OFF': 0, 'SIX_ON_ONE_OFF': 1, 'TWO_ON_TWO_OFF': 2,
        'THREE_ON_THREE_OFF': 3, 'SHIFT': 4, 'FLEXIBLE': 5, 'OTHER': 6
    }
    features['primary_schedule'] = schedule_map.get(features['work_schedules'][0], -1) if features['work_schedules'] else -1

    return features


def extract_working_hours(wh) -> Dict[str, Any]:
    """Extract working hours features."""
    features = {'working_hours': []}

    if wh is None or not isinstance(wh, list):
        return features

    for fmt_obj in wh:
        if isinstance(fmt_obj, dict) and 'workingHoursElement' in fmt_obj:
            hours = fmt_obj['workingHoursElement']
            if isinstance(hours, list):
                features['working_hours'].extend(hours)

    hours_values = []
    for h in features['working_hours']:
        if isinstance(h, str) and h.startswith('HOURS_'):
            try:
                hours_values.append(int(h.replace('HOURS_', '')))
            except:
                pass

    features['min_hours'] = min(hours_values) if hours_values else np.nan
    features['max_hours'] = max(hours_values) if hours_values else np.nan
    features['has_flexible'] = 1 if 'FLEXIBLE' in features['working_hours'] else 0

    return features


def extract_vacancy_properties(vp) -> Dict[str, Any]:
    """Extract vacancy properties features."""
    features = {
        'is_premium': 0, 'has_ai_assistant': 0, 'has_neuro_survey': 0,
        'has_neuro_call_summary': 0, 'has_neuro_response_analyzer': 0,
        'has_search_label': 0, 'has_search_logo': 0, 'has_premium_position': 0,
        'has_auto_renewal': 0, 'is_standard': 0, 'is_standard_plus': 0,
        'num_properties': 0
    }

    if vp is None:
        return features

    calc_states = vp.get('calculatedStates', {}).get('HH', {})
    features['is_premium'] = 1 if calc_states.get('premium', False) else 0

    prop_names = calc_states.get('filteredPropertyNames', [])
    feature_map = {
        'HH_AI_ASSISTANT': 'has_ai_assistant',
        'HH_NEURO_SURVEY': 'has_neuro_survey',
        'HH_NEURO_CALL_SUMMARY': 'has_neuro_call_summary',
        'HH_NEURO_RESPONSE_ANALYZER': 'has_neuro_response_analyzer',
        'HH_SEARCH_RESULTS_LABEL': 'has_search_label',
        'HH_SEARCH_RESULTS_LOGO': 'has_search_logo',
        'HH_SEARCH_RESULTS_PREMIUM_POSITION': 'has_premium_position',
        'HH_AUTO_RENEWAL': 'has_auto_renewal',
        'HH_STANDARD': 'is_standard',
        'HH_STANDARD_PLUS': 'is_standard_plus'
    }

    for prop in prop_names:
        if prop in feature_map:
            features[feature_map[prop]] = 1

    features['num_properties'] = len(prop_names)

    return features


FEATURE_COLUMNS = [
    # Geography
    'area_id', 'area_name',
    # Industry
    'industry_primary', 'num_industries',
    # Professional role
    'primary_role_id', 'num_roles',
    # Employment
    'employment_type', 'employment_form', 'work_experience_encoded',
    # Compensation
    'salary_from', 'salary_to', 'salary_currency', 'salary_gross',
    'salary_mode', 'salary_frequency', 'has_salary',
    # Work format
    'is_remote', 'is_on_site', 'is_field_work',
    # Schedule
    'primary_schedule',
    # Hours
    'min_hours', 'max_hours', 'has_flexible',
    # Vacancy properties
    'is_premium', 'has_ai_assistant', 'has_neuro_survey',
    'has_neuro_call_summary', 'has_neuro_response_analyzer',
    'has_search_label', 'has_search_logo', 'has_premium_position',
    'has_auto_renewal', 'is_standard', 'is_standard_plus',
    'num_properties',
    # Company
    'company_trusted', 'company_category', 'company_country_id',
    'company_accredited_it', 'company_org_form_id',
    # Time
    'vacancy_age_days'
]

CAT_COLUMNS = [
    'area_name', 'industry_primary', 'employment_type', 'employment_form',
    'salary_currency', 'salary_mode', 'salary_frequency', 'company_category'
]

NUM_COLUMNS = [c for c in FEATURE_COLUMNS if c not in CAT_COLUMNS]


def engineer_features(vacancies_df: pd.DataFrame, industries_df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer features from raw vacancy data.
    Same logic used in both training and inference.
    """
    if len(vacancies_df) == 0:
        return vacancies_df

    df = vacancies_df.copy()

    # Parse timestamps
    df['creation_time'] = df['creationTime'].apply(parse_datetime)
    df['publication_time'] = df['publicationTime'].apply(parse_datetime)
    df['scraped_at'] = df['scrapedAt'].apply(parse_datetime)

    # Calculate vacancy age in days (critical feature)
    df['vacancy_age_days'] = (df['scraped_at'] - df['publication_time']).dt.total_seconds() / (24 * 3600)
    df['vacancy_age_days'] = df['vacancy_age_days'].clip(lower=0)

    # Fill NaT with median
    if df['vacancy_age_days'].isna().any():
        median_age = df['vacancy_age_days'].median()
        df['vacancy_age_days'] = df['vacancy_age_days'].fillna(median_age if not pd.isna(median_age) else 0)

    # Extract compensation features
    comp_features = df['compensation'].apply(extract_compensation_features)
    comp_df = pd.DataFrame(comp_features.tolist())
    df = pd.concat([df, comp_df], axis=1)

    # Extract area features
    area_features = df['area'].apply(extract_area_features)
    area_df = pd.DataFrame(area_features.tolist())
    df = pd.concat([df, area_df], axis=1)

    # Extract company features
    company_features = df['company'].apply(extract_company_features)
    company_df = pd.DataFrame(company_features.tolist())
    df = pd.concat([df, company_df], axis=1)

    # Merge with industries
    df['company_id_str'] = df['company_id'].astype(str)
    industries_df['_id_str'] = industries_df['_id'].astype(str)
    df = df.merge(
        industries_df[['_id_str', 'industries']],
        left_on='company_id_str',
        right_on='_id_str',
        how='left'
    )

    # Process industries
    df['industry_primary'] = df['industries'].apply(
        lambda x: x[0] if isinstance(x, list) and len(x) > 0 else 'unknown'
    )
    df['num_industries'] = df['industries'].apply(
        lambda x: len(x) if isinstance(x, list) else 0
    )

    # Extract professional roles
    role_features = df['professionalRoleIds'].apply(extract_professional_roles)
    role_df = pd.DataFrame(role_features.tolist())
    df = pd.concat([df, role_df], axis=1)

    # Extract work formats
    wf_features = df['workFormats'].apply(extract_work_formats)
    wf_df = pd.DataFrame(wf_features.tolist())
    df = pd.concat([df, wf_df], axis=1)

    # Extract schedule features
    sched_features = df['workScheduleByDays'].apply(extract_schedule_features)
    sched_df = pd.DataFrame(sched_features.tolist())
    df = pd.concat([df, sched_df], axis=1)

    # Extract working hours
    wh_features = df['workingHours'].apply(extract_working_hours)
    wh_df = pd.DataFrame(wh_features.tolist())
    df = pd.concat([df, wh_df], axis=1)

    # Extract vacancy properties
    vp_features = df['vacancyProperties'].apply(extract_vacancy_properties)
    vp_df = pd.DataFrame(vp_features.tolist())
    df = pd.concat([df, vp_df], axis=1)

    # Employment features
    df['employment_type'] = df['employment'].apply(
        lambda x: x.get('@type', 'UNKNOWN') if isinstance(x, dict) else 'UNKNOWN'
    )

    # Work experience encoding
    exp_map = {'noExperience': 0, 'between1And3': 1, 'between3And6': 2, 'moreThan6': 3}
    df['work_experience_encoded'] = df['workExperience'].map(exp_map).fillna(-1).astype(int)

    # Employment form
    df['employment_form'] = df['employmentForm'].fillna('UNKNOWN')

    return df


def prepare_features_for_inference(df: pd.DataFrame, preprocessor_info: Dict) -> pd.DataFrame:
    """Prepare features using saved preprocessor (same as training)."""
    feature_cols = preprocessor_info['feature_cols']
    cat_cols = preprocessor_info['cat_cols']
    num_cols = preprocessor_info['num_cols']
    cat_encoders = preprocessor_info['cat_encoders']
    scaler = preprocessor_info['num_scaler']

    # Ensure all feature columns exist
    for col in feature_cols:
        if col not in df.columns:
            if col in cat_cols:
                df[col] = 'unknown'
            else:
                df[col] = np.nan

    X = df[feature_cols].copy()

    # Handle missing values (same as training)
    for col in num_cols:
        if col in X.columns:
            X[col] = X[col].fillna(X[col].median() if not X[col].isna().all() else 0)

    for col in cat_cols:
        if col in X.columns:
            X[col] = X[col].fillna('unknown').astype(str)

    # Encode categorical features using saved encoders
    from sklearn.preprocessing import LabelEncoder
    for col in cat_cols:
        if col in X.columns and col in cat_encoders:
            le = cat_encoders[col]
            # Handle unseen categories - ensure 'unknown' is in classes
            # If 'unknown' not in classes, add it by fitting on combined data
            if 'unknown' not in le.classes_:
                # Create new encoder with 'unknown' included
                new_le = LabelEncoder()
                new_le.fit(np.append(le.classes_, 'unknown'))
                le = new_le
            # Map unseen to 'unknown'
            X[col] = X[col].apply(lambda x: x if x in le.classes_ else 'unknown')
            X[col] = le.transform(X[col])
        elif col in X.columns:
            # Fallback: create new encoder
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])

    # Scale numeric features using saved scaler
    if num_cols:
        X[num_cols] = scaler.transform(X[num_cols])

    return X