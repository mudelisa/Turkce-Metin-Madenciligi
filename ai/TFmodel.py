import tensorflow as tf

class MyModel(tf.keras.Model):
  def __init__(self, vocab_size, embedding_dim, rnn_units):
    super().__init__()
    self.embedding = tf.keras.layers.Embedding(vocab_size, embedding_dim)
    self.gru = tf.keras.layers.GRU(rnn_units, return_sequences=True, return_state=True)
    self.dense = tf.keras.layers.Dense(vocab_size)

  def call(self, inputs, states=None, return_state=False, training=False):
    x = self.embedding(inputs)
    x, states = self.gru(x, initial_state=states)
    x = self.dense(x)

    if return_state:
      return x, states
    return x


class OneStep(tf.keras.Model):
  def __init__(self, model, chars_from_ids, ids_from_chars, temperature=1.0):
    super().__init__()
    self.temperature = temperature
    self.model = model
    self.chars_from_ids = chars_from_ids
    self.ids_from_chars = ids_from_chars

    # SADECE UNK kullan (duplicate yok)
    skip_ids = self.ids_from_chars(['[UNK]'])

    # Dense mask oluştur (Sparse yerine)
    vocab_size = len(ids_from_chars.get_vocabulary())

    mask = tf.zeros([vocab_size], dtype=tf.float32)

    mask = tf.tensor_scatter_nd_update(
        mask,
        indices=tf.expand_dims(skip_ids, axis=1),
        updates=tf.fill([tf.shape(skip_ids)[0]], -float('inf'))
    )

    self.prediction_mask = mask


  @tf.function
  def generate_one_step(self, inputs, states=None):
    input_chars = tf.strings.unicode_split(inputs, 'UTF-8')
    input_ids = self.ids_from_chars(input_chars).to_tensor()

    predicted_logits, states = self.model(
        inputs=input_ids,
        states=states,
        return_state=True
    )

    predicted_logits = predicted_logits[:, -1, :]
    predicted_logits = predicted_logits / self.temperature

    # mask uygula
    predicted_logits = predicted_logits + self.prediction_mask

    predicted_ids = tf.random.categorical(predicted_logits, num_samples=1)
    predicted_ids = tf.squeeze(predicted_ids, axis=-1)

    predicted_chars = self.chars_from_ids(predicted_ids)

    return predicted_chars, states