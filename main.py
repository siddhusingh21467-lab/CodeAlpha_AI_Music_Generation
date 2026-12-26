
import os
import random
import numpy as np
import tensorflow as tf

from music21 import converter, note, chord, stream, instrument, tempo

# -----------------------------
# PROJECT SETTINGS
# -----------------------------

DATASET_PATH = "dataset/midi_files"
OUTPUT_FILE = "generated_music.mid"

SEQUENCE_LENGTH = 16
EPOCHS = 30

# -----------------------------
# STEP 1: LOAD MIDI FILES
# -----------------------------

def load_midi_data():

    all_notes = []

    os.makedirs(DATASET_PATH, exist_ok=True)

    files = [
        f for f in os.listdir(DATASET_PATH)
        if f.lower().endswith((".mid", ".midi"))
    ]

    if not files:
        raise FileNotFoundError(
            "No MIDI files found! Add MIDI files to dataset/midi_files."
        )

    for filename in files:

        file_path = os.path.join(DATASET_PATH, filename)

        try:
            midi = converter.parse(file_path)

            for element in midi.flatten().notes:

                if isinstance(element, note.Note):
                    all_notes.append(element.pitch.midi)

                elif isinstance(element, chord.Chord):
                    all_notes.append(element.root().midi)

            print("Loaded:", filename)

        except Exception as error:
            print("Could not load", filename, error)

    if len(all_notes) <= SEQUENCE_LENGTH:
        raise ValueError(
            "Not enough notes! Add more or longer MIDI files."
        )

    print("Total notes collected:", len(all_notes))

    return all_notes


# -----------------------------
# STEP 2: PREPROCESS DATA
# -----------------------------

def prepare_sequences(notes):

    inputs = []
    outputs = []

    for i in range(len(notes) - SEQUENCE_LENGTH):

        sequence = notes[i:i + SEQUENCE_LENGTH]
        next_note = notes[i + SEQUENCE_LENGTH]

        inputs.append(sequence)
        outputs.append(next_note)

    X = np.array(inputs)
    y = np.array(outputs)

    print("Training sequences:", len(X))

    return X, y


# -----------------------------
# STEP 3: BUILD LSTM MODEL
# -----------------------------

def build_model():

    model = tf.keras.Sequential([

        tf.keras.layers.Input(shape=(SEQUENCE_LENGTH,)),

        tf.keras.layers.Embedding(
            input_dim=128,
            output_dim=64
        ),

        tf.keras.layers.LSTM(128),

        tf.keras.layers.Dense(128, activation="softmax")

    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    return model


# -----------------------------
# STEP 4: TRAIN MODEL
# -----------------------------

def train_model(model, X, y):

    print("\nTraining AI music model...\n")

    model.fit(
        X,
        y,
        epochs=EPOCHS,
        batch_size=32,
        verbose=1
    )

    print("\nTraining completed!")

    return model


# -----------------------------
# STEP 5: GENERATE MUSIC
# -----------------------------

def generate_music(model, notes, length=100):

    seed = random.randint(
        0,
        len(notes) - SEQUENCE_LENGTH - 1
    )

    pattern = notes[seed:seed + SEQUENCE_LENGTH]

    generated_notes = []

    for _ in range(length):

        prediction_input = np.array([pattern])

        prediction = model.predict(
            prediction_input,
            verbose=0
        )[0]

        # Temperature controls randomness
        temperature_value = 0.8

        prediction = np.log(
            np.maximum(prediction, 1e-8)
        ) / temperature_value

        exp_predictions = np.exp(prediction)

        probabilities = (
            exp_predictions / np.sum(exp_predictions)
        )

        predicted_note = np.random.choice(
            range(128),
            p=probabilities
        )

        generated_notes.append(int(predicted_note))

        pattern = pattern[1:] + [int(predicted_note)]

    return generated_notes


# -----------------------------
# STEP 6: SAVE MUSIC AS MIDI
# -----------------------------

def save_midi(generated_notes):

    music = stream.Stream()

    music.append(instrument.Piano())
    music.append(tempo.MetronomeMark(number=110))

    for pitch in generated_notes:

        new_note = note.Note(pitch)

        new_note.quarterLength = 0.5

        music.append(new_note)

    music.write("midi", fp=OUTPUT_FILE)

    print("\nGenerated music saved as:", OUTPUT_FILE)


# -----------------------------
# MAIN FUNCTION
# -----------------------------

def main():

    print("==============================")
    print(" AI MUSIC GENERATION PROJECT ")
    print("       USING LSTM MODEL       ")
    print("==============================")

    # Load dataset
    notes = load_midi_data()

    # Preprocess dataset
    X, y = prepare_sequences(notes)

    # Build deep learning model
    model = build_model()

    # Train model
    train_model(model, X, y)

    # Generate new music
    generated_notes = generate_music(
        model,
        notes,
        length=100
    )

    # Save generated music
    save_midi(generated_notes)

    # Save trained model
    model.save("music_model.keras")

    print("\nAI MUSIC GENERATION COMPLETED!")


if __name__ == "__main__":
    main()
