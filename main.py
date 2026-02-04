import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from nltk.corpus import stopwords
import nltk
from sklearn.model_selection import train_test_split
import numpy as np

##nltk.download('stopwords')

# Загрузка
data = pd.read_parquet('train.parquet')

#чистим текст
def clean_text(text):
    text = re.sub(r'[^а-яёa-z0-9\s]', ' ', text.lower())
    return re.sub(r'\s+', ' ', text).strip()


data['text_clean'] = data['text'].apply(clean_text)

#Разделили на train и val
train_data, val_data = train_test_split(
    data,
    test_size=0.2,
    random_state=42,
    stratify=data[['integrity', 'factuality', 'truthfulness']]
)
stop_words = stopwords.words('russian')
def get_task_specific_stopwords(task_name):
    base_stopwords = stopwords.words('russian')
    
    # Шумовые слова
    noise_words = [
        'здравствуйте', 'спасибо', 'пожалуйста', 'хочу', 'купить', 'очень',
        'бесплатно', 'фото', 'казино', 'онлайн', 'доставка', 'рецепт', 'тебе',
        'мне', 'вам', 'вас', 'вами', 'всем', 'всех', 'всего', 'всю', 'все',
        'всегда', 'всюду', 'всюду', 'всюду', 'всюду', 'всюду'
    ]
    
    if task_name == 'integrity':
        return base_stopwords + noise_words + [
            'сша', 'москве', 'украины', 'псориаза', 'опыт', 'работы'
        ]
    
    elif task_name == 'factuality':
        return base_stopwords + noise_words + [
            'знаю', 'вашего', 'тебе', 'бесплатно', 'рецепт'
        ]
    
    elif task_name == 'truthfulness':
        return base_stopwords + noise_words + [
            'жизни', 'описание', 'деньги', 'гороскоп'
        ]
    
    return base_stopwords

def create_task_pipeline(train_data, val_data, task_name):
    """
    Создаёт независимый пайплайн для одной задачи
    
    train_data -- общий train-датасет (до фильтрации)
    val_data -- общий val-датасет (до фильтрации)
    task_name -- 'integrity', 'factuality', 'truthfulness'
    
    Возвращает:
    Словарь с векторизатором, моделью и данными для валидации
    """
    
    # 1. ФИЛЬТРУЕМ ДАННЫЕ ПОД КОНКРЕТНУЮ ЗАДАЧУ
    train_mask = train_data[task_name] != 0.5
    val_mask = val_data[task_name] != 0.5
    
    task_train = train_data[train_mask].copy()
    task_val = val_data[val_mask].copy()
    
    print(f"Размеры после фильтрации: Train={len(task_train)}, Val={len(task_val)}")

    
    stopW= get_task_specific_stopwords(task_name)
    
    y_train = task_train[task_name].astype(int)
    y_val = task_val[task_name].astype(int)
    
    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1,3),
        stop_words=stopW
    ).fit(task_train['text_clean'])
    
    X_train = vectorizer.transform(task_train['text_clean'])
    X_val = vectorizer.transform(task_val['text_clean'])
    
    model = LogisticRegression(
        class_weight='balanced',
        random_state=42,
        max_iter=1000
    ).fit(X_train, y_train)
    
    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]
    top_negative = sorted(zip(coefs, feature_names))[:10]
    y_pred = model.predict(X_val)
    
    f1_class_0 = f1_score(y_val, y_pred, pos_label=0)
    f1_class_1 = f1_score(y_val, y_pred, pos_label=1)
    
    cm = confusion_matrix(y_val, y_pred)
    print(f"\nConfusion matrix для {task_name}:")
    print(f"[[{cm[0,0]} {cm[0,1]}]")
    print(f" [{cm[1,0]} {cm[1,1]}]]")
    
    print(f"F1 для класса 0: {f1_class_0:.4f}")
    print(f"F1 для класса 1: {f1_class_1:.4f}")
    class_balance = np.bincount(y_train)
    print(f"{task_name.capitalize()} | F1 (class 0): {f1_class_0:.4f} | Class balance: {class_balance}")
    thresholds = np.arange(0.1, 0.9, 0.05)
    y_proba = model.predict_proba(X_val)[:, 1]
    f1_scores = [f1_score(y_val, (y_proba < t).astype(int), pos_label=0) for t in thresholds]
    best_threshold = thresholds[np.argmax(f1_scores)]

    print(f"Лучший порог для {task_name}: {best_threshold:.2f} (F1={max(f1_scores):.4f})")
    return {
        'vectorizer': vectorizer,
        'model': model,
        'X_val': X_val,
        'y_val': y_val,
        'f1': f1_class_0,
        'threshold': best_threshold,
        'f1': max(f1_scores)
    }


integrity_pipe = create_task_pipeline(train_data, val_data, 'integrity')
factuality_pipe = create_task_pipeline(train_data, val_data, 'factuality')
truthfulness_pipe = create_task_pipeline(train_data, val_data, 'truthfulness')

print("Генерация submission.csv")

test = pd.read_parquet('test.parquet')
test['text_clean'] = test['text'].apply(clean_text)
print(f"Test shape: {test.shape}")

pipes = {
    'integrity': integrity_pipe,
    'factuality': factuality_pipe,
    'truthfulness': truthfulness_pipe
}

predictions = {}
for task, pipe in pipes.items():
    print(f"\n--- {task.upper()} ---")
    X_test = pipe['vectorizer'].transform(test['text_clean'])
    proba_class1 = pipe['model'].predict_proba(X_test)[:, 1]
    if task == 'integrity':
        threshold = 0.40
    elif task == 'factuality':
        threshold = 0.35
    else:
        threshold = 0.30
    y_pred = (proba_class1 < threshold).astype(int)
    predictions[task] = y_pred
    print(f"Доля класса 0: {y_pred.mean():.1%} (threshold={pipe['threshold']:.2f})")

submission = pd.DataFrame({
    'uuid': test.index.astype(str),
    'integrity': predictions['integrity'],
    'factuality': predictions['factuality'],
    'truthfulness': predictions['truthfulness']
})

submission.to_csv('submission.csv', index=False)
print("\nСоздаём submission.csv")
print("\nПервые 5 строк:")
print(submission.head(10))
print("\nРАСПРЕДЕЛЕНИЕ КЛАССОВ:")
print(submission.iloc[:,1:].describe())
print(submission.iloc[:,1:].mean(axis=0))  # Доля 1