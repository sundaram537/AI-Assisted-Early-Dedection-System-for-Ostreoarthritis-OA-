"""Calculate current WOMAC scores directly from the 24 answers (OAI 0-4 coding)."""

def calculate_current_womac(pain, stiffness, physical_function):
    if len(pain) != 5 or len(stiffness) != 2 or len(physical_function) != 17:
        raise ValueError("Expected 5 pain, 2 stiffness and 17 physical-function answers.")
    values = [float(v) for v in list(pain) + list(stiffness) + list(physical_function)]
    if any(v < 0 or v > 4 for v in values):
        raise ValueError("Each OAI WOMAC item must be between 0 and 4.")
    pain_score = sum(values[:5])          # 0-20
    stiffness_score = sum(values[5:7])    # 0-8
    function_score = sum(values[7:])      # 0-68
    total = pain_score + stiffness_score + function_score  # 0-96
    return {
        "pain_score": pain_score,
        "pain_max": 20,
        "stiffness_score": stiffness_score,
        "stiffness_max": 8,
        "physical_function_score": function_score,
        "physical_function_max": 68,
        "womac_total": total,
        "womac_max": 96,
        "interpretation": "Numeric WOMAC symptom score only; no clinical severity band is assigned by this prototype."
    }

if __name__ == "__main__":
    print(calculate_current_womac([1, 2, 1, 1, 2], [1, 2], [1] * 17))
