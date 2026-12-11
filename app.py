# Imporiting Necessary Libraries
import streamlit as st
from PIL import Image
import io
import numpy as np
import tensorflow as tf
from utils import clean_image, get_prediction, make_results


def build_and_load_model(path='model.h5'):
    """Builds the dual-backbone Xception + DenseNet121 ensemble and loads trained weights."""
    try:
        xception_base = tf.keras.applications.xception.Xception(
            include_top=False, weights=None, input_shape=(512, 512, 3)
        )
    except Exception:
        xception_base = tf.keras.applications.xception.Xception(
            include_top=False, weights='imagenet', input_shape=(512, 512, 3)
        )
    
    xception_model = tf.keras.models.Sequential([
        xception_base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(4, activation='softmax')
    ])

    try:
        densenet_base = tf.keras.applications.densenet.DenseNet121(
            include_top=False, weights=None, input_shape=(512, 512, 3)
        )
    except Exception:
        densenet_base = tf.keras.applications.densenet.DenseNet121(
            include_top=False, weights='imagenet', input_shape=(512, 512, 3)
        )

    densenet_model = tf.keras.models.Sequential([
        densenet_base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(4, activation='softmax')
    ])

    inputs = tf.keras.Input(shape=(512, 512, 3))
    xception_output = xception_model(inputs)
    densenet_output = densenet_model(inputs)

    outputs = tf.keras.layers.average([densenet_output, xception_output])
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    model.load_weights(path)
    return model


# Alias for backward compatibility
load_model = build_and_load_model


def main():
    # Streamlit cached loader
    if hasattr(st, "cache_resource"):
        cached_loader = st.cache_resource(build_and_load_model)
    elif hasattr(st, "cache"):
        cached_loader = st.cache(allow_output_mutation=True)(build_and_load_model)
    else:
        cached_loader = build_and_load_model

    # Removing Menu
    hide_streamlit_style = """
            <style>
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            </style>
            """
    st.markdown(hide_streamlit_style, unsafe_allow_html=True) 

    # Loading the Model
    model = cached_loader('model.h5')

    # Title and Description
    st.title('Plant Disease Detection')
    st.write("Just Upload your Plant's Leaf Image and get predictions if the plant is healthy or not")

    # Setting the files that can be uploaded
    uploaded_file = st.file_uploader("Choose an Image file", type=["png", "jpg", "jpeg"])

    # If there is a uploaded file, start making prediction
    if uploaded_file is not None:
        # Display progress and text
        progress = st.text("Crunching Image")
        my_bar = st.progress(0)
        i = 0
        
        # Reading the uploaded image
        image = Image.open(io.BytesIO(uploaded_file.read()))
        st.image(np.array(Image.fromarray(
            np.array(image)).resize((700, 400), Image.LANCZOS)), width=None)
        my_bar.progress(i + 40)
        
        # Cleaning the image
        cleaned = clean_image(image)
        
        # Making the predictions
        predictions, predictions_arr = get_prediction(model, cleaned)
        my_bar.progress(i + 30)
        
        # Making the results
        result = make_results(predictions, predictions_arr)
        
        # Removing progress bar and text after prediction done
        my_bar.progress(i + 30)
        progress.empty()
        my_bar.empty()
        
        # Show the results
        st.write(f"The plant {result['status']} with {result['prediction']} prediction.")


if __name__ == '__main__':
    main()
