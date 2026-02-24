import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

################### LogPdf #################
def Logpdf(X, mean, cov):
    n_features = X.shape[1]
    diff = X - mean
    cov = cov + 1e-6 * np.eye(n_features) # to ignore if the matrix is singular 
    det = np.linalg.det(cov)
    inv = np.linalg.inv(cov)
    term1 = n_features * np.log(2 * np.pi)
    term2 = np.sum(diff @ inv * diff, axis=1)
    return -0.5 * (term1 + np.log(det) + term2)

################ Gaussian Model ############
def TrainGM(X_train, y_train):
    labels = np.unique(y_train)
    means, covs = [], []
    for c in labels:
        Xc = X_train[y_train==c]
        means.append(np.mean(Xc, axis=0))
        covs.append(np.cov(Xc, rowvar=False))
    return labels, means, covs

def TestGM(X_test, labels, means, covs):
    m = X_test.shape[0]
    n_classes = len(labels)
    LL = np.zeros((m, n_classes))
    for i in range(n_classes):
        mean = means[i]
        cov = covs[i]
        LL[:, i] = Logpdf(X_test, mean, cov)
    Y_pred = labels[np.argmax(LL, axis=1)]
    return Y_pred, LL

################ Gaussian Mixture Model ###################

def init_GMM(X, K):
    n_samples ,m_features= X.shape
    alpha = np.ones(K)/K
    index = np.random.choice(n_samples, K, replace=False)
    means = X[index]
    covs = [np.cov(X, rowvar=False) for _ in range(K)]
    return alpha, means, covs

def E_step(X, alpha, means, covs):
    n_samples ,m_features= X.shape
    K = len(alpha)
    gammas = np.zeros((n_samples, K))
    for k in range(K):
        gammas[:, k] = np.log(alpha[k]) + Logpdf(X, means[k], covs[k])
    max_log = np.max(gammas, axis=1, keepdims=True)
    gammas = np.exp(gammas - max_log)
    gammas /= np.sum(gammas, axis=1, keepdims=True)
    return gammas

def M_step(X, gammas):
    n_samples, n_features = X.shape
    K = gammas.shape[1]
    alpha = np.zeros(K)
    means, covs = [], []
    for k in range(K):
        Nk = np.sum(gammas[:, k])
        alpha[k] = Nk / n_samples
        mu_k = np.sum(gammas[:, k].reshape(-1,1) * X, axis=0)/Nk
        means.append(mu_k)
        diff = X - mu_k
        cov_k = (diff.T @ (diff * gammas[:, k].reshape(-1,1)))/Nk
        covs.append(cov_k)
    return alpha, means, covs

def EM_GMM(X, K, max_iter=50, tol=1e-4):
    alpha, means, covs = init_GMM(X, K)
    prev_ll = -np.inf

    for _ in range(max_iter):
        gammas = E_step(X, alpha, means, covs)
        alpha, means, covs = M_step(X, gammas)
        log_probs = np.zeros((X.shape[0], K))
        
        for k in range(K):
            log_probs[:, k] = np.log(alpha[k] + 1e-10) + Logpdf(X, means[k], covs[k])

        max_log = np.max(log_probs, axis=1, keepdims=True)
        shifted = log_probs - max_log
        exp_shifted = np.exp(shifted)
        sum_exp = np.sum(exp_shifted, axis=1, keepdims=True)
        log_sum_exp = np.log(sum_exp)
        log_px = max_log + log_sum_exp  # shape (n_samples, 1)
        ll = np.sum(log_px)
        if abs(ll - prev_ll) < tol: 
            break
        prev_ll = ll
        
    return alpha, means, covs, gammas


def TrainGMM_per_class(X_train, y_train, K=3, max_iter=20):
    labels = np.unique(y_train)
    all_alpha, all_means, all_covs = [], [], []
    for c in labels:
        Xc = X_train[y_train==c]
        alpha, means, covs, _ = EM_GMM(Xc, K, max_iter)
        all_alpha.append(alpha)
        all_means.append(means)
        all_covs.append(covs)
    return labels, all_alpha, all_means, all_covs

def PredictGMM(X_test, labels, all_alpha, all_means, all_covs):
    y_pred = []
    for x in X_test:
        probs = []
        x = x.reshape(1,-1)
        for c in range(len(labels)):
            prob_c = sum(all_alpha[c][k] * np.exp(Logpdf(x, all_means[c][k], all_covs[c][k]))
                for k in range(len(all_alpha[c])))
            probs.append(prob_c.item())  
        y_pred.append(labels[np.argmax(probs)])
    return np.array(y_pred)

############ Empirical ROC for all 10 classes ##############
def ComputeROC(scores, y_true, labels):
    roc_data = {}
    for i, c in enumerate(labels):
        y_bin = (y_true == c).astype(int)
        thresh = np.linspace(np.min(scores[:, i]), np.max(scores[:, i]), 100)
        tpr = []
        fpr = []
        for t in thresh:
            TP = np.sum((scores[:, i] >= t) & (y_bin == 1))
            FP = np.sum((scores[:, i] >= t) & (y_bin == 0))
            FN = np.sum((scores[:, i] < t) & (y_bin == 1))
            TN = np.sum((scores[:, i] < t) & (y_bin == 0))
            tpr.append(TP / (TP + FN + 1e-10))
            fpr.append(FP / (FP + TN + 1e-10))
        roc_data[c] = {'fpr': fpr, 'tpr': tpr}
    return roc_data


def PlotROC(roc_data, title='Empirical ROC'):
    plt.figure(figsize=(12, 8))
    for c, data in roc_data.items():
        plt.plot(data['fpr'], data['tpr'], label=f'Class {c}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('FPR')
    plt.ylabel('TPR')
    plt.title(title)
    plt.legend()
    plt.show()


# --------- Main ----------
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
X, y = mnist.data, mnist.target.astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# PCA
pca = PCA(n_components=40)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)

# Train GM
labels_gm, means_gm, covs_gm = TrainGM(X_train, y_train)
y_pred_gm, scores_gm = TestGM(X_test, labels_gm, means_gm, covs_gm)
acc_gm = np.mean(y_pred_gm==y_test)

# Train GMM
labels_gmm, all_alpha, all_means, all_covs = TrainGMM_per_class(X_train, y_train, K=7, max_iter=100)
y_pred_gmm = PredictGMM(X_test, labels_gmm, all_alpha, all_means, all_covs)
acc_gmm = np.mean(y_pred_gmm==y_test)

print(f"GM Accuracy: {acc_gm:.4f}")
print(f"GMM Accuracy: {acc_gmm:.4f}")

###############################################################################

n_samples = X_test.shape[0]
n_classes = len(labels_gmm)
scores_gmm_model = np.zeros((n_samples, n_classes))

for i in range(n_samples):
    x = X_test[i:i+1, :] 
    for c in range(n_classes):
        log_probs = []
        for k in range(len(all_alpha[c])):
            log_probs.append(np.log(all_alpha[c][k]) + Logpdf(x, all_means[c][k], all_covs[c][k]))
        max_log = np.max(log_probs)
        prob_c = max_log + np.log(np.sum(np.exp(log_probs - max_log)))
        scores_gmm_model[i, c] = prob_c

roc_data_GM = ComputeROC(scores_gm, y_test, labels_gm)
PlotROC(roc_data_GM,title='Empirical ROC - GM')

roc_data_GMM=ComputeROC(scores_gmm_model, y_test, labels_gmm)
PlotROC(roc_data_GMM,title='Empirical ROC - GMM')
