import customtkinter as ctk
from tkinter import filedialog
from PIL import Image
import tensorflow as tf
import numpy as np
import os


class_names = [
    'Pepper_bell__Bacterial_spot',
    'Pepper_bell__healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato_Bacterial_spot',
    'Tomato_Early_blight',
    'Tomato_Late_blight',
    'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato_Target_Spot',
    'Tomato_Tomato_YellowLeaf__Curl_Virus',
    'Tomato_Tomato_mosaic_virus',
    'Tomato_healthy'
]


treatments = {
    'Bacterial_spot': "පොටෑසියම් බයිකාබනේට් අඩංගු දිලීර නාශකයක් භාවිතා කරන්න.",
    'Early_blight': "රෝගී පත්‍ර ඉවත් කර පුළුස්සා දමන්න. මැන්කොසෙබ් වැනි නාශකයක් යොදන්න.",
    'Late_blight': "අධික තෙතමනය පාලනය කරන්න. තඹ අඩංගු (Copper based) දිලීර නාශකයක් යොදන්න.",
    'healthy': "ශාකය නිරෝගීයි! නියමිත පරිදි පොහොර සහ ජලය ලබා දෙන්න.",
    'Spider_mites': "කොහොඹ තෙල් මිශ්‍රණයක් පත්‍ර වලට ඉසින්න.",
    'Yellow_Leaf_Curl_Virus': "සුදු මැස්සන් පාලනය කරන්න. රෝගී පැල වහාම ඉවත් කරන්න."
}

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("green")


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("AI Plant Doctor - Dashboard")
        self.geometry("1000x650")


        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)


        self.sidebar = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")

        self.logo_label = ctk.CTkLabel(self.sidebar, text="PLANT AI", font=ctk.CTkFont(size=24, weight="bold"))
        self.logo_label.pack(pady=30)

        self.btn_upload = ctk.CTkButton(self.sidebar, text="Upload Image", command=self.upload_image)
        self.btn_upload.pack(pady=20, padx=20)

        self.label_mode = ctk.CTkLabel(self.sidebar, text="UI Theme:", anchor="w")
        self.label_mode.pack(padx=20, pady=(100, 0))
        self.mode_menu = ctk.CTkOptionMenu(self.sidebar, values=["Dark", "Light"], command=self.change_appearance_mode)
        self.mode_menu.pack(padx=20, pady=10)


        self.main_frame = ctk.CTkFrame(self, corner_radius=15)
        self.main_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")

        self.header = ctk.CTkLabel(self.main_frame, text="Disease Diagnosis Dashboard",
                                   font=ctk.CTkFont(size=22, weight="bold"))
        self.header.pack(pady=20)


        self.image_frame = ctk.CTkFrame(self.main_frame, width=400, height=300, fg_color="black")
        self.image_frame.pack(pady=10)
        self.img_label = ctk.CTkLabel(self.image_frame, text="No Image Selected")
        self.img_label.pack(expand=True, fill="both")


        self.result_box = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.result_box.pack(pady=20, fill="x", padx=40)

        self.res_name = ctk.CTkLabel(self.result_box, text="Detected: ---", font=ctk.CTkFont(size=20, weight="bold"),
                                     text_color="#2ecc71")
        self.res_name.pack()

        self.res_conf = ctk.CTkLabel(self.result_box, text="Confidence: 0%", font=ctk.CTkFont(size=14))
        self.res_conf.pack()

        self.treatment_text = ctk.CTkTextbox(self.main_frame, height=100, font=ctk.CTkFont(size=13))
        self.treatment_text.pack(pady=10, padx=40, fill="x")
        self.treatment_text.insert("0.0", "Treatment suggestion will appear here...")


        self.model = None
        if os.path.exists("final_plant_disease_model.h5"):
            self.model = tf.keras.models.load_model("final_plant_disease_model.h5")

    def upload_image(self):
        path = filedialog.askopenfilename()
        if path:
            img = Image.open(path)
            ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(400, 300))
            self.img_label.configure(image=ctk_img, text="")
            self.predict(path)

    def predict(self, path):
        if self.model is None:
            self.treatment_text.delete("0.0", "end")
            self.treatment_text.insert("0.0", "Error: Model file not found!")
            return

        img = tf.keras.preprocessing.image.load_img(path, target_size=(224, 224))
        img_arr = tf.keras.preprocessing.image.img_to_array(img)
        img_arr = np.expand_dims(img_arr, axis=0)

        preds = self.model.predict(img_arr)
        idx = np.argmax(preds[0])
        name = class_names[idx]
        conf = preds[0][idx] * 100

        self.res_name.configure(text=f"Detected: {name.replace('___', ' ')}")
        self.res_conf.configure(text=f"Confidence: {conf:.2f}%")


        suggestion = "ප්‍රශස්ත ප්‍රතිකාර සඳහා කෘෂිකාර්මික උපදෙස් ලබා ගන්න."
        for key in treatments:
            if key in name:
                suggestion = treatments[key]

        self.treatment_text.delete("0.0", "end")
        self.treatment_text.insert("0.0", f"Treatment: {suggestion}")

    def change_appearance_mode(self, new_mode):
        ctk.set_appearance_mode(new_mode)


if __name__ == "__main__":
    app = App()
    app.mainloop()