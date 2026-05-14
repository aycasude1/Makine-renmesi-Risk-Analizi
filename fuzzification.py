def fuzzy_three_value(x, y, z):
    if x == y == z == 0:
        return 0
    elif x == y == z == 1:
        return 1
    else:
        return 0.5


def apply_fuzzification(df):
    df["active_neg"] = 1 - df["active"]

    df["other_factors"] = df.apply(
        lambda r: fuzzy_three_value(r["smoke"], r["alco"], r["active_neg"]),
        axis=1
    )

    def new_target(row):
        age = row["age"]
        gender = row["gender"]
        other = row["other_factors"]

        if gender == 1:
            if age < 55:
                return 0 if other == 0 else (0.5 if other == 0.5 else 1)
            else:
                return 1 if other == 1 else 0.5
        else:
            if age < 45:
                return 0 if other == 0 else (0.5 if other == 0.5 else 1)
            else:
                return 1 if other == 1 else 0.5

    df["target_fuzzy"] = df.apply(new_target, axis=1)

    return df