#%%
from sentence_transformers import SentenceTransformer
import numpy as np
#%%
# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Our "document"
chunks = [
    "Refund period is 37 days",
    "Shipping takes 5 days",
    "Customer support available 24/7"
]

# STEP 1: Create embeddings
chunk_embeddings = model.encode(chunks)

# STEP 2: User query
query = "How long can I return an item?"
query_embedding = model.encode([query])

# STEP 3: Similarity search (cosine similarity)
scores = np.dot(chunk_embeddings, query_embedding.T).flatten()

# STEP 4: Get best match
best_index = np.argmax(scores)

print("Most relevant chunk:")
print(chunks[best_index])

# %%
from pypdf import PdfReader

def load_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    
    for page in reader.pages:
        text += page.extract_text()
    
    return text


text = load_pdf("cs788.pdf")
print(text[:500])

# %%
def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


chunks = chunk_text(text)
print("Number of chunks:", len(chunks))

# %%
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

chunk_embeddings = model.encode(chunks)
print(chunk_embeddings.shape)

# %%
import numpy as np

def retrieve(query, chunks, chunk_embeddings, top_k=3):
    query_embedding = model.encode([query])
    
    # Cosine similarity using dot product
    scores = np.dot(chunk_embeddings, query_embedding.T).flatten()
    
    # Get top results
    top_indices = np.argsort(scores)[-top_k:][::-1]
    
    return [chunks[i] for i in top_indices]


query = "What is this document about?"
relevant_chunks = retrieve(query, chunks, chunk_embeddings)

print("\nRetrieved context:\n")
for c in relevant_chunks:
    print("-", c[:400])

# %%
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
#%%
def generate_answer(query, context_chunks):
    context = "\n\n".join(context_chunks[:3])  # IMPORTANT limit

    prompt = f"""
    Answer the question using only the context.

    Context:
    {context}

    Question: {query}

    Answer:
    """

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, max_new_tokens=150)

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

#%%



from transformers import pipeline
generator = pipeline("text2text", model="google/flan-t5-base")
#%%
def generate_answer(query, context_chunks):
    context = " ".join(context_chunks)
    
    prompt = f"""
    Answer the question based only on the context below.

    Context:
    {context}

    Question:
    {query}
    """
    
    result = generator(prompt, max_length=200)
    return result[0]["generated_text"]
#%%

answer = generate_answer(query, relevant_chunks)
print("\nANSWER:\n", answer)

# %%
import pandas as pd

df = pd.DataFrame({
    "user_id": [1,1,2,2,2,3],
    "amount": [100, 200, 50, 300, 150, 400],
    "is_fraud": [0, 1, 0, 0, 1, 0]
})

# %%
df_tr_amount_grouped = df.groupby('user_id').agg({'amount':sum, 'amount_cnt':count,'is_fraud':sum})
# %%
df_tr_amount_grouped['fraud_rate'] = df_tr_amount_grouped['is_fraud']/df_tr_amount_grouped['amount_cnt']

result = (
    df.groupby("user_id")
      .agg(
          total_amount=("amount", "sum"),
          tx_count=("amount", "count"),
          fraud_count=("is_fraud", "sum")
      )
)

result["fraud_rate"] = result["fraud_count"] / result["tx_count"]

result = result.drop(columns="fraud_count").reset_index()
#%%
import pandas as pd

df = pd.DataFrame({
    "age": [25, 30, None, 22, None],
    "salary": [50000, 60000, 55000, None, 52000],
    "city": ["NY", "LA", "NY", "LA", "NY"]
})
#%%
numeric_cols = df.select_dtypes(include="number").columns
# %%
df = df.fillna(value='mean')

from encodings import OneHotEncoder as ohe

enc = ohe.Encoder()
df['city'] = df['city'].enc()

from normalizer import Normalizer as n
num_feat = df.dtypes.numeric
norm = n.Normalizer()
for feat in num_feat:
    df[feat] = df[feat].norm()
#%%
df = pd.DataFrame({
    "customer_id" :[1,2,3],
    "city" :['Boston', 'New River', 'Astana'],
    "purchase_amount" : [200, None, 0]}
)
# %%
df_agg = df.groupby('city')['purchase_amount'].mean()
df['purchase_amount'] = df['purchase_amount'].fillna(df['purchase_amount'].mean())
# %%
import torch
import torch.nn as nn

class SimpleNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10,32)
        self.relu = nn.ReLU
        self.fc2 = nn.Linear(32,1)
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
#%%
model = SimpleNN()
#%%
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=.001)
# %%
x = torch.rand(10, 10)
y = torch.rand(10,1)
output = model(x)

np_arr = np.array(output)
loss = criterion(output, y)

optimizer.zero_grad()
loss.backward()

optimizer.step()
# %%
