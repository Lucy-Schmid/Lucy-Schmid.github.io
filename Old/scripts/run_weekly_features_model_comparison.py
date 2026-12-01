
from pathlib import Path
import json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc, confusion_matrix, classification_report,
    balanced_accuracy_score)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data" / "Lithium_Weekly_Features_Model_Ready_Dataset.csv"
OUT = ROOT / "Weekly_Features_Results"
FIG = OUT / "figures"
TAB = OUT / "tables"
for p in (FIG, TAB): p.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
TARGET = "Selected lithium carbonate price (CNY/t)"
CLASS_ORDER = ["Low", "Medium", "High"]
CLASS_IDS = [0, 1, 2]
ID = dict(enumerate(CLASS_ORDER))
TO_ID = {v:k for k,v in ID.items()}
JAPAN_IMPORT = "Japan, Import Prices, Yen Basis, Lithium Carbonates, Index, 2020 = 100"

def multiclass_ovr_auc(estimator, X, y):
    probs = probabilities(estimator, X)
    y = np.asarray(y)
    vals = []
    for k in CLASS_IDS:
        binary = (y == k).astype(int)
        if len(np.unique(binary)) == 2:
            vals.append(roc_auc_score(binary, probs[:, k]))
    return float(np.mean(vals)) if vals else 0.5

def probabilities(model, X):
    raw = model.predict_proba(X)
    out = np.zeros((len(X), 3))
    for j, cls in enumerate(model.classes_):
        out[:, int(cls)] = raw[:, j]
    return out

def class_auc_by_class(y, p):
    out = {}
    for k, name in enumerate(CLASS_ORDER):
        binary = (np.asarray(y) == k).astype(int)
        out[name] = roc_auc_score(binary, p[:, k]) if len(np.unique(binary)) == 2 else np.nan
    vals = [v for v in out.values() if np.isfinite(v)]
    return (float(np.mean(vals)) if vals else np.nan), out

def markov_matrix(labels, alpha):
    counts = np.zeros((3,3), dtype=float)
    y = np.asarray(labels, dtype=int)
    for a,b in zip(y[:-1], y[1:]): counts[a,b] += 1
    probs = (counts + alpha) / (counts.sum(axis=1, keepdims=True) + 3*alpha)
    return counts, probs

def markov_fold_auc(y_train, train_idx, val_idx, alpha):
    _, trans = markov_matrix(np.asarray(y_train)[train_idx], alpha)
    p = []
    for j in val_idx:
        current = int(np.asarray(y_train)[j-1]) if j > 0 else int(np.asarray(y_train)[train_idx[-1]])
        p.append(trans[current])
    yv = np.asarray(y_train)[val_idx]
    scores=[]
    for k in CLASS_IDS:
        b=(yv==k).astype(int)
        if len(np.unique(b))==2: scores.append(roc_auc_score(b, np.asarray(p)[:,k]))
    return np.mean(scores) if scores else np.nan

def main():
    processed = pd.read_csv(ROOT / "Data" / "Lithium_Weekly_Features_Model_Ready_Dataset.csv", parse_dates=["Target observation date"])
    processed = processed.sort_values("Target observation date").set_index("Target observation date")
    target_next = processed["Next-week lithium carbonate price (CNY/t)"]
    features = [c for c in processed.columns if c != "Next-week lithium carbonate price (CNY/t)"]
    X = processed[features].copy()
    y_price = target_next.copy()
    split = int(len(y_price)*0.80)
    ytr_price, yte_price = y_price.iloc[:split], y_price.iloc[split:]
    low, high = ytr_price.quantile([1/3, 2/3])
    ytr = pd.cut(ytr_price, [-np.inf, low, high, np.inf],
                 labels=CLASS_ORDER, include_lowest=True).astype(str).map(TO_ID).astype(int)
    yte = pd.cut(yte_price, [-np.inf, low, high, np.inf],
                 labels=CLASS_ORDER, include_lowest=True).astype(str).map(TO_ID).astype(int)
    Xtr, Xte = X.iloc[:split].copy(), X.iloc[split:].copy()
    usable = Xtr.notna().any(axis=0)
    Xtr, Xte = Xtr.loc[:,usable], Xte.loc[:,usable]
    # Keep feature list and coverage transparent.
    pd.DataFrame({"Feature":Xtr.columns,
                  "Train nonmissing":Xtr.notna().sum().values,
                  "Train missing %":100*Xtr.isna().mean().values}).to_csv(TAB/"feature_coverage.csv",index=False)
    class_dist = pd.DataFrame({
        "Training":pd.Series(ytr.map(ID)).value_counts().reindex(CLASS_ORDER,fill_value=0),
        "Test":pd.Series(yte.map(ID)).value_counts().reindex(CLASS_ORDER,fill_value=0)})
    class_dist.to_csv(TAB/"class_distribution.csv")

    models = {
      "Logistic Regression": (make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
          LogisticRegression(max_iter=4000,class_weight="balanced",random_state=RANDOM_STATE)),
          {"logisticregression__C":[0.1,1,10]}),
      "Gradient Boosting": (make_pipeline(SimpleImputer(strategy="median"),
          GradientBoostingClassifier(random_state=RANDOM_STATE)),
          {"gradientboostingclassifier__n_estimators":[50,100],
           "gradientboostingclassifier__learning_rate":[0.05,0.1],
           "gradientboostingclassifier__max_depth":[1,2]}),
      "XGBoost": (make_pipeline(SimpleImputer(strategy="median"),
          XGBClassifier(objective="multi:softprob",num_class=3,eval_metric="mlogloss",
              tree_method="hist",random_state=RANDOM_STATE,n_jobs=1)),
          {"xgbclassifier__n_estimators":[50,100],
           "xgbclassifier__max_depth":[2,3],
           "xgbclassifier__learning_rate":[0.05,0.1],
           "xgbclassifier__subsample":[1.0]}),
      "Random Forest": (make_pipeline(SimpleImputer(strategy="median"),
          RandomForestClassifier(class_weight="balanced",random_state=RANDOM_STATE,n_jobs=1)),
          {"randomforestclassifier__n_estimators":[200],
           "randomforestclassifier__max_depth":[3,5],
           "randomforestclassifier__min_samples_leaf":[2,4],
           "randomforestclassifier__max_features":["sqrt"]})
    }
    cv = TimeSeriesSplit(n_splits=5, test_size=12)
    searches, tuning_rows = {}, []
    for name,(est,grid) in models.items():
        search = GridSearchCV(est,grid,scoring=multiclass_ovr_auc,cv=cv,
                              refit=True,n_jobs=1,error_score="raise")
        search.fit(Xtr,ytr)
        searches[name]=search
        tuning_rows.append({"Model":name,"Mean CV ROC-AUC (OVR)":search.best_score_,
                            "Best parameters":json.dumps(search.best_params_,default=str)})
    tuning = pd.DataFrame(tuning_rows).sort_values("Mean CV ROC-AUC (OVR)",ascending=False)
    tuning.to_csv(TAB/"hyperparameter_tuning_summary.csv",index=False)

    # Tune Markov transition smoothing separately on same expanding-window folds.
    markov_rows=[]
    for alpha in [0.01,0.1,0.5,1.0,2.0,5.0]:
        vals=[markov_fold_auc(ytr, a,b,alpha) for a,b in cv.split(Xtr)]
        markov_rows.append({"Model":"Markov","Alpha":alpha,
                            "Mean CV ROC-AUC (OVR)":np.nanmean(vals)})
    markov_tune=pd.DataFrame(markov_rows).sort_values("Mean CV ROC-AUC (OVR)",ascending=False)
    markov_tune.to_csv(TAB/"markov_tuning.csv",index=False)
    best_alpha=float(markov_tune.iloc[0]["Alpha"])

    # Compare every model on training-only CV ROC-AUC. Markov is a legitimate baseline
    # and may win overall; retain a separate best feature-based estimator for importance.
    best_feature_name=str(tuning.iloc[0]["Model"])
    best_name = "Markov" if float(markov_tune.iloc[0]["Mean CV ROC-AUC (OVR)"]) >= float(tuning.iloc[0]["Mean CV ROC-AUC (OVR)"]) else best_feature_name
    metric_rows=[]
    predictions={}
    for name,search in searches.items():
        p=probabilities(search.best_estimator_,Xte)
        pred=np.argmax(p,axis=1)
        auc_macro, aucs=class_auc_by_class(yte,p)
        metric_rows.append({"Model":name,"Selection CV ROC-AUC":search.best_score_,
          "Test ROC-AUC OVR (available classes)":auc_macro,
          "Low ROC-AUC":aucs["Low"],"Medium ROC-AUC":aucs["Medium"],"High ROC-AUC":aucs["High"],
          "Accuracy":accuracy_score(yte,pred),"Balanced accuracy":balanced_accuracy_score(yte,pred),
          "Macro precision":precision_score(yte,pred,labels=CLASS_IDS,average="macro",zero_division=0),
          "Macro recall":recall_score(yte,pred,labels=CLASS_IDS,average="macro",zero_division=0),
          "Macro F1":f1_score(yte,pred,labels=CLASS_IDS,average="macro",zero_division=0),
          "High precision":precision_score(yte,pred,labels=[2],average="macro",zero_division=0),
          "High recall":recall_score(yte,pred,labels=[2],average="macro",zero_division=0),
          "High F1":f1_score(yte,pred,labels=[2],average="macro",zero_division=0)})
        predictions[name]=(p,pred)
    # Markov baseline test probabilities.
    _, trans=markov_matrix(ytr,best_alpha)
    pmark=[]
    previous=np.r_[np.asarray(ytr)[-1],np.asarray(yte)[:-1]]
    for curr in previous: pmark.append(trans[int(curr)])
    pmark=np.asarray(pmark); predmark=np.argmax(pmark,axis=1)
    ma, mauc=class_auc_by_class(yte,pmark)
    metric_rows.append({"Model":"Markov","Selection CV ROC-AUC":float(markov_tune.iloc[0]["Mean CV ROC-AUC (OVR)"]),
      "Test ROC-AUC OVR (available classes)":ma,"Low ROC-AUC":mauc["Low"],"Medium ROC-AUC":mauc["Medium"],"High ROC-AUC":mauc["High"],
      "Accuracy":accuracy_score(yte,predmark),"Balanced accuracy":balanced_accuracy_score(yte,predmark),
      "Macro precision":precision_score(yte,predmark,labels=CLASS_IDS,average="macro",zero_division=0),
      "Macro recall":recall_score(yte,predmark,labels=CLASS_IDS,average="macro",zero_division=0),
      "Macro F1":f1_score(yte,predmark,labels=CLASS_IDS,average="macro",zero_division=0),
      "High precision":precision_score(yte,predmark,labels=[2],average="macro",zero_division=0),
      "High recall":recall_score(yte,predmark,labels=[2],average="macro",zero_division=0),
      "High F1":f1_score(yte,predmark,labels=[2],average="macro",zero_division=0)})
    metrics=pd.DataFrame(metric_rows).sort_values("Selection CV ROC-AUC",ascending=False)
    metrics.to_csv(TAB/"holdout_model_comparison.csv",index=False)

    # Charts: metric comparison table is CSV; grouped chart gives accuracy/F1/AUC.
    plot=metrics.set_index("Model")[["Accuracy","Macro F1","Test ROC-AUC OVR (available classes)"]]
    ax=plot.plot(kind="bar",figsize=(11,6))
    ax.set_ylim(0,1); ax.set_ylabel("Score"); ax.set_title("Weekly chronological holdout model comparison")
    ax.set_xlabel(""); ax.tick_params(axis="x",rotation=20); ax.grid(axis="y",alpha=.25)
    plt.tight_layout(); plt.savefig(FIG/"model_metric_comparison.png",dpi=180); plt.close()

    # ROC curves for CV-selected best feature-based model; omit undefined classes.
    if best_name == "Markov":
        pbest, predbest = pmark, predmark
    else:
        pbest, predbest = predictions[best_name]
    fig,ax=plt.subplots(figsize=(7,6))
    for k,label in enumerate(CLASS_ORDER):
        binary=(np.asarray(yte)==k).astype(int)
        if len(np.unique(binary))<2: continue
        fpr,tpr,_=roc_curve(binary,pbest[:,k])
        ax.plot(fpr,tpr,label=f"{label} (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0,1],[0,1],"--",color="grey")
    ax.set(xlabel="False positive rate",ylabel="True positive rate",
           title=f"One-vs-rest ROC curves — {best_name}")
    ax.legend(); ax.grid(alpha=.25); plt.tight_layout()
    plt.savefig(FIG/"best_model_roc_curves.png",dpi=180); plt.close()

    cm=confusion_matrix(yte,predbest,labels=CLASS_IDS)
    fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(cm,cmap="Blues")
    ax.set_xticks(range(3),CLASS_ORDER); ax.set_yticks(range(3),CLASS_ORDER)
    ax.set_xlabel("Predicted regime"); ax.set_ylabel("Actual regime")
    ax.set_title(f"Confusion matrix — {best_name}")
    for i in range(3):
        for j in range(3): ax.text(j,i,str(cm[i,j]),ha="center",va="center")
    fig.colorbar(im,ax=ax); plt.tight_layout()
    plt.savefig(FIG/"best_model_confusion_matrix.png",dpi=180); plt.close()

    # Export test predictions and class probabilities for all models.
    hold=pd.DataFrame({"Target observation date":yte_price.index,
                       "Actual regime":pd.Series(yte,index=yte.index).map(ID)})
    for name,(p,pred) in predictions.items():
        hold[f"{name} prediction"]=pd.Series(pred,index=yte.index).map(ID).values
        for k,label in enumerate(CLASS_ORDER): hold[f"{name} P({label})"]=p[:,k]
    hold["Markov prediction"]=pd.Series(predmark,index=yte.index).map(ID).values
    hold.to_csv(TAB/"holdout_predictions_and_probabilities.csv",index=False)

    # Best estimator permutation importance (holdout ROC scorer).
    est=searches[best_feature_name].best_estimator_
    try:
        perm=permutation_importance(est,Xte,yte,scoring=multiclass_ovr_auc,
                                    n_repeats=10,random_state=RANDOM_STATE,n_jobs=1)
        imp=pd.DataFrame({"Feature":Xte.columns,"Mean importance":perm.importances_mean,
                          "Std":perm.importances_std}).sort_values("Mean importance",ascending=False)
        imp.to_csv(TAB/"best_model_permutation_importance.csv",index=False)
        top=imp.head(15).sort_values("Mean importance")
        fig,ax=plt.subplots(figsize=(9,6))
        ax.barh(top["Feature"],top["Mean importance"],xerr=top["Std"])
        ax.set_title(f"Permutation importance — {best_feature_name}")
        ax.set_xlabel("Decrease in ROC-AUC when shuffled")
        plt.tight_layout(); plt.savefig(FIG/"best_model_feature_importance.png",dpi=180); plt.close()
    except Exception as e:
        (OUT/"permutation_importance_note.txt").write_text(str(e))

    # Machine-readable run summary.
    summary={"best_overall_model_by_cv_roc_auc":best_name,
      "best_feature_model_by_cv_roc_auc":best_feature_name,
      "best_feature_model_cv_roc_auc":float(searches[best_feature_name].best_score_),
      "best_overall_cv_roc_auc":float(markov_tune.iloc[0]["Mean CV ROC-AUC (OVR)"]) if best_name=="Markov" else float(searches[best_feature_name].best_score_),
      "markov_best_alpha":best_alpha,
      "low_cutoff_cny_per_tonne":float(low),"high_cutoff_cny_per_tonne":float(high),
      "train_rows":int(len(Xtr)),"test_rows":int(len(Xte)),
      "train_period":[str(ytr_price.index.min().date()),str(ytr_price.index.max().date())],
      "test_target_period":[str(yte_price.index.min().date()),str(yte_price.index.max().date())],
      "features_used":list(Xtr.columns),
      "test_class_counts":{ID[k]:int((yte==k).sum()) for k in CLASS_IDS},
      "note":"Best feature model is selected using training-only expanding-window CV ROC-AUC; holdout metrics are final evaluation. Per-class ROC-AUC is undefined where test lacks positive or negative examples."}
    (OUT/"run_summary.json").write_text(json.dumps(summary,indent=2))
    (OUT/"best_model.txt").write_text(
      f"Best overall model selected by mean expanding-window CV ROC-AUC: {best_name}\\n"
      f"Best feature-based model: {best_feature_name}\\n"
      f"Best feature model CV ROC-AUC: {searches[best_feature_name].best_score_:.4f}\\n"
      f"Best feature model parameters: {searches[best_feature_name].best_params_}\\n"
      f"Markov baseline best alpha: {best_alpha}\\n")
    print(metrics.to_string(index=False))
    print("\nBEST OVERALL:",best_name,
          "CV AUC", (markov_tune.iloc[0]["Mean CV ROC-AUC (OVR)"] if best_name=="Markov" else searches[best_feature_name].best_score_))
    print("BEST FEATURE MODEL:",best_feature_name)
    print("Training/test rows:",len(Xtr),len(Xte),"Features:",len(features))
    print("Cutoffs:",low,high,"Test class counts:",summary["test_class_counts"])

if __name__=="__main__": main()
