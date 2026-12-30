from sklearn.model_selection import train_test_split


def split_data(df):
    """Stratified 60/20/20 split retaining the original test partition."""
    X = df.drop(columns="ArrDel15")
    y = df["ArrDel15"].astype(int)
    train, test, yt, ytest = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    train, val, yt, yval = train_test_split(
        train, yt, test_size=0.25, random_state=42, stratify=yt
    )
    return train, val, test, yt, yval, ytest
