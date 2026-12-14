"""Run python -m cnn_demo.gradcam to plot the most confident held-out example of each outcome."""
import matplotlib.pyplot as plt
import torch

from cnn.encoder import SAMPLE_RATE, TRIM_SECONDS
from cnn_demo.encoder import FIGURES, THRESHOLD, folds
from cnn_demo.classification import fit_classifier


def grad_cam(model, x, demo, positive):
    """Explain the predicted class using the last convolutional features."""
    features = model.encoder(x[None])
    logit = model.predict_from_features(features, demo[None])[0]
    target = logit if positive else -logit
    grad, = torch.autograd.grad(target, features)
    weights = grad.mean(dim=-1, keepdim=True)
    return (weights * features).sum(dim=1).detach().relu().numpy()


def main():
    torch.set_num_threads(2)
    examples = {}
    for x_train, train_scores, x, scores, _ in folds():
        model = fit_classifier(x_train, (train_scores > THRESHOLD).float())
        with torch.no_grad():
            probs = model(x).sigmoid()
        for signal, demo, score, prob in zip(*x, scores.tolist(), probs.tolist()):
            positive = prob > 0.5
            correct = positive == (score > THRESHOLD)
            key = (correct, positive)
            confidence = max(prob, 1 - prob)
            if key not in examples or confidence > examples[key][0]:
                examples[key] = confidence, signal, score, grad_cam(model, signal, demo, positive)

    FIGURES.mkdir(exist_ok=True)
    for (correct, positive), (confidence, signal, score, cam) in examples.items():
        outcome = 'correct' if correct else 'incorrect'
        label = 'stressed' if positive else 'not-stressed'
        time = torch.arange(signal.size(-1)) / SAMPLE_RATE + TRIM_SECONDS
        fig, ax = plt.subplots(figsize=(14, 3), layout='constrained')
        ax.plot(time, signal[0], color='black', linewidth=0.7)
        ax.imshow(cam, extent=[time[0], time[-1], *ax.get_ylim()], aspect='auto',
                  cmap='Reds', alpha=0.65, vmin=0)
        ax.set(xlabel='Time (s)', ylabel='Normalized ECG',
               title=f'CNN + age + sex · {outcome.title()} · predicted {label} ({confidence:.1%}) · STAI-S {score:.0f}')
        path = FIGURES / f'gradcam-{outcome}-{label}.png'
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f'Saved {path}')


if __name__ == '__main__':
    main()
