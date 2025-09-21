from sklearn.ensemble import GradientBoostingClassifier


def ModelHandler(X_train, y_train):
    model = GradientBoostingClassifier()
    model.fit(X_train, y_train)
    params = GetModelParams(model)
    print ("Model Parameters: ", params)
    return model

def GetModelParams(model):
    return model.get_params()

def SetModelParams(model, **params):
    model.set_params(**params)
    return model



