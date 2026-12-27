"""Request and response models; ranges follow the UCI attribute documentation."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Patient(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "age": 63,
                    "sex": 1,
                    "chest_pain_type": 1,
                    "resting_bp": 145,
                    "cholesterol": 233,
                    "fasting_blood_sugar": 1,
                    "rest_ecg": 2,
                    "max_heart_rate": 150,
                    "exercise_angina": 0,
                    "st_depression": 2.3,
                    "st_slope": 3,
                    "major_vessels": 0,
                    "thalassemia": 6,
                }
            ]
        },
    )

    age: int = Field(ge=18, le=100, description="Age in years")
    sex: Literal[0, 1] = Field(description="0 = female, 1 = male")
    chest_pain_type: Literal[1, 2, 3, 4] = Field(
        description="1 typical angina, 2 atypical angina, 3 non-anginal, 4 asymptomatic"
    )
    resting_bp: float = Field(ge=60, le=250, description="Resting blood pressure (mm Hg)")
    cholesterol: float = Field(ge=80, le=700, description="Serum cholesterol (mg/dl)")
    fasting_blood_sugar: Literal[0, 1] = Field(description="1 if above 120 mg/dl")
    rest_ecg: Literal[0, 1, 2] = Field(
        description="0 normal, 1 ST-T abnormality, 2 left ventricular hypertrophy"
    )
    max_heart_rate: float = Field(ge=50, le=250, description="Maximum heart rate achieved")
    exercise_angina: Literal[0, 1] = Field(description="1 if exercise induced chest pain")
    st_depression: float = Field(ge=-3, le=7, description="ST depression induced by exercise")
    st_slope: Literal[1, 2, 3] = Field(description="1 upsloping, 2 flat, 3 downsloping")
    major_vessels: Literal[0, 1, 2, 3] = Field(description="Vessels coloured by fluoroscopy")
    thalassemia: Literal[3, 6, 7] = Field(description="3 normal, 6 fixed defect, 7 reversible")


class Prediction(BaseModel):
    prediction: Literal[0, 1]
    label: Literal["no disease", "disease"]
    confidence: float = Field(description="Model probability of the predicted class")
