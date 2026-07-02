from tkinter import *
import tkinter.filedialog
from PIL import Image, ImageTk
from detection.detect_meshes import create_meshes
from ui.draw_over_image import draw_to_highlight
from ui.settings_popup import create_popup
from prompting.prompting import return_prompt_result
import cv2

# init root frame
_ROOT = Tk()
_ROOT.title("Mathematical Value Analyzer of Circuits")
_ROOT.geometry("1000x500")
_ROOT.grid_columnconfigure(0, weight=7)  # 80%
_ROOT.grid_columnconfigure(1, weight=3)  # 20%
_ROOT.grid_rowconfigure(0, weight=1)

# -----left frame, is to contain details involving image upload and the image-----
_left_frame = None
_button_frame = None # button frame for left frame
_image_contents_frame = None # image contents frame for left frame

# -----right frame, is to contain details involving the generated prompt and the results-----
_right_frame = None
_text_box_frame = None
_text_box_buttons_frame = None

# -----other flags and variables-----
_has_image_uploaded = False
_current_image_filepath = ""
_current_image_tk = None
_current_meshes = []

def _analyze_image():
    global _current_image_filepath, _current_image_tk, _current_meshes

    # get all info
    _current_meshes, component_list, value_marker_list, corner_list, line_list = create_meshes(_current_image_filepath)

    # draw on _current_image_tk
    highlighted_image = draw_to_highlight(_current_image_filepath, _current_meshes, component_list, value_marker_list, corner_list, line_list)
    highlighted_image = cv2.cvtColor(highlighted_image, cv2.COLOR_BGR2RGB)
    highlighted_image_pil = Image.fromarray(highlighted_image)
    _current_image_tk = ImageTk.PhotoImage(highlighted_image_pil)

    _create_left_frames(True)
    _create_right_frame()

def _create_llm_results():
    global _current_meshes
    prompt_result = return_prompt_result(_current_meshes)

    _create_left_frames(True)
    _create_right_frame(prompt_result)

def _upload_image():
    global _current_image_filepath, _current_image_tk

    _current_image_filepath = tkinter.filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[
            ("Image Files", "*.png *.jpg *.jpeg *.gif *.bmp"),
            ("All Files", "*.*")
        ]
    )
    if not _current_image_filepath: return

    # set current image and fix its height to be 800 pixels
    pil_image = Image.open(_current_image_filepath)
    # keep aspect ratio
    aspect_ratio = pil_image.width / pil_image.height
    new_width = int(300 * aspect_ratio)
    pil_image = pil_image.resize((new_width, 300))
    _current_image_tk = ImageTk.PhotoImage(pil_image)

    # set contents
    _create_left_frames(True)
    _create_right_frame()

def _remove_image():
    global _current_image_tk, _current_image_filepath, _current_meshes

    _current_image_tk = None
    _current_image_filepath = ""
    _current_meshes = []

    # set contents
    _create_left_frames(False)
    _create_right_frame()

def _create_left_frames(has_image_uploaded: bool | None = False):
    global _left_frame, _button_frame, _image_contents_frame, _current_image_tk, _has_image_uploaded

    _has_image_uploaded = has_image_uploaded

    # -----set left frame-----
    if _left_frame is None: _left_frame = Frame(_ROOT)

    if _left_frame is not None: _left_frame.grid(row=0, column=0, sticky="nsew", padx=20)

    # for centering within _left_frame
    _center_frame = Frame(_left_frame)
    _center_frame.place(relx=0.5, rely=0.5, anchor="center")

    # -----set image contents frame-----
    if _image_contents_frame is not None: _image_contents_frame.destroy()
    _image_contents_frame = Frame(_center_frame)
    _image_contents_frame.pack(pady=20)

    if has_image_uploaded: Label(_image_contents_frame, image=_current_image_tk).pack(pady=20)
    else: Label(_image_contents_frame, text="No image uploaded").pack(pady=20)

    # -----set button frame-----
    if _button_frame is not None: _button_frame.destroy()
    _button_frame = Frame(_center_frame)
    _button_frame.pack(pady=20)

    # if an image has already been uploaded, only buttons for removing and replacing image
    if has_image_uploaded:
        Button(
            _button_frame,
            text="Analyze Image",
            command=lambda: _analyze_image()
        ).pack(side="left", padx=5)
        Button(
            _button_frame,
            text="Change Image",
            command=lambda: _upload_image()
        ).pack(side="left", padx=5)
        Button(
            _button_frame,
            text="Reset Image",
            command=lambda: _remove_image()
        ).pack(side="left", padx=5)
    # otherwise, just the upload button
    else:
        Button(
            _button_frame,
            text="Select Image",
            command=lambda: _upload_image()
        ).pack()

def _create_right_frame(llm_result: str | None = None):
    global _right_frame, _text_box_frame, _text_box_buttons_frame
    # -----set left frame-----
    if _right_frame is None: _right_frame = Frame(_ROOT)

    if _right_frame is not None:
        _right_frame.grid(row=0, column=1, sticky="nsew", padx=5)

    # ----- bordered box -----
    if _text_box_frame is not None: _text_box_frame.destroy()
    _text_box_frame = Frame(
        _right_frame,
        bd=2,
        relief="solid"
    )
    _text_box_frame.pack(fill="both", expand=True, padx=1, pady=1)
    _text_box_frame.pack_propagate(False)

    # -----set current text contents-----
    text_widget = Text(
        _text_box_frame,
        wrap="word"
    )

    text_widget.pack(fill="both", expand=True, padx=1, pady=1)

    # insert text safely
    text_widget.insert("1.0", _string_to_put_in_text_box(llm_result))
    text_widget.config(state="disabled")

    # -----button row-----
    if _text_box_buttons_frame is not None: _text_box_buttons_frame.destroy()
    _text_box_buttons_frame = Frame(_right_frame)
    _text_box_buttons_frame.pack(pady=10)
    Button(
        _text_box_buttons_frame,
        text="Submit",
        state=("active" if len(_current_meshes) > 0 else "disabled"),
        command=lambda: _create_llm_results()
    ).pack(side="left", padx=5)

    Button(
        _text_box_buttons_frame,
        text="Settings",
        command=lambda: create_popup(_ROOT)
    ).pack(side="left", padx=5)

def _string_to_put_in_text_box(llm_result: str | None = None) -> str:
    global _has_image_uploaded, _current_meshes
    if _has_image_uploaded:
        if len(_current_meshes) > 0:
            mesh_string = ""
            for mesh_index, mesh_member in enumerate(_current_meshes):
                mesh_string = mesh_string + f"Mesh {mesh_index}:\n"
                mesh_string = mesh_string + str(mesh_member)
            if llm_result is not None and len(llm_result) > 0:
                mesh_string = mesh_string + "\n" + llm_result
            return mesh_string
        else: return "No meshes could be detected from the image..."
    else: return "Analysis results will appear here..."

def create_panel():
    # define initial screen
    _create_left_frames(False)
    _create_right_frame()

    # init and display root
    _ROOT.mainloop()