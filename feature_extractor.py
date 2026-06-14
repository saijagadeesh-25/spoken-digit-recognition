import os
import numpy as np
import librosa

def extract_mfcc(file_path):
  audio , sr = librosa.load(file_path, sr = None)

  n_samples = len(audio)
  n_fft = min(2048, n_samples)
  
  mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13, n_fft=n_fft, hop_length=n_fft//2)

  delta = librosa.feature.delta(mfccs, width=3)
  delta_delta = librosa.feature.delta(mfccs,width=3, order=2)

  combined = np.vstack([mfccs, delta, delta_delta])
  return combined.T

def build_codebook(all_features, n_clusters=64):
  rng = np.random.default_rng(42)
  idx = rng.choice(len(all_features), size=min(10000, n_clusters), replace=False)
  centroids = all_features[idx].copy()

  for iteration in range(10):
    diffs     = all_features[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    distances = np.sum(diffs**2, axis=2)
    labels    = np.argmin(distances, axis=1)
    
    new_centroids = np.zeros_like(centroids)
    for k in range(n_clusters):
      members = all_features[labels == k]
      if len(members) > 0:
        new_centroids[k] = members.mean(axis=0)
      else:
        new_centroids[k] = centroids[k]
    if np.allclose(centroids, new_centroids, atol=1e-4):
            print(f"K-means converged at iteration {iteration+1}")
            break
    centroids = new_centroids
  return centroids

def quantize(features, codebook):
    diffs     = features[:, np.newaxis, :] - codebook[np.newaxis, :, :]
    distances = np.sum(diffs**2, axis=2)
    return np.argmin(distances, axis=1).astype(int)


def prepare_data(data_dir):
  train_features = {i: [] for i in range(10)}
  test_features = {i: [] for i in range(10)}

  for filename in os.listdir(data_dir):
    if not filename.lower().endswith('.wav'):
        continue
    try:                                          
        name = filename.replace('.wav', '')
        parts = name.split('_')

        if len(parts) < 2:
           print(f"Skipping file with unexpected name format: {filename}")
           continue
        digit = int(parts[0])

        if not parts[1].startswith("speaker"):
           print(f"Skipping file with unexpected name format: {filename}")
           continue
        
        speaker = int(parts[1].replace("speaker", ""))

        features = extract_mfcc(file_path=os.path.join(data_dir, filename))

        if 1 <= speaker <= 5:
            train_features[digit].append(features)
        elif speaker == 6:
            test_features[digit].append(features)
        else:
            print(f"Skipping file with unexpected speaker number: {filename}")
        
    except Exception as e:
      print(f"skipping {filename}: {e}")
      continue
  all_train = np.vstack([seq for d in range(10) for seq in train_features[d]])
  mean = all_train.mean(axis=0)
  std  = all_train.std(axis=0) + 1e-8

  for d in range(10):
     train_features[d] = [(seq - mean) / std for seq in train_features[d]]
     test_features[d]  = [(seq - mean) / std for seq in test_features[d]]
  
  return train_features, test_features

if __name__ == "__main__":
  DATA_PATH = r"C:\Users\saivi\Downloads\AI_assignmeeent-1\data\recordings"
  train_set , test_set = prepare_data(DATA_PATH)
  print("Data loaded successfully!")
