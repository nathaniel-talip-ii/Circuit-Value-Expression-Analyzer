# this is a popup that defines the settings for the program
from tkinter import *
from tkinter import messagebox
import ui.settings as settings

def _save_settings_from_popup(setting_widgets: dict[tuple[str, str], Entry | StringVar], popup: Toplevel):
    for (category, setting_name), widget in setting_widgets.items():
        if isinstance(widget, StringVar):
            raw_value = widget.get()
        else:
            raw_value = widget.get()

        default_value = settings.SETTINGS.get_setting(category, setting_name)
        parsed_value = settings.parse_setting_value(raw_value, default_value)
        settings.SETTINGS.update_setting(category, setting_name, parsed_value)

    settings.SETTINGS.save_to_txt()
    popup.destroy()
    messagebox.showinfo("Settings", "Settings saved successfully.")


def create_popup(root: Tk):
    # define the popup
    popup = Toplevel(root)
    popup.title("Settings")
    popup.geometry("1100x650")
    popup.transient(root)
    popup.grab_set()
    popup.resizable(True, True)

    # ----- outer frame -----
    outer_frame = Frame(popup)
    outer_frame.pack(fill="both", expand=True, padx=10, pady=10)

    # ----- canvas + scrollbar for scrolling -----
    canvas = Canvas(outer_frame)
    scrollbar = Scrollbar(outer_frame, orient="vertical", command=canvas.yview)
    scrollable_frame = Frame(canvas)

    scrollable_frame.bind(
        "<Configure>",
        lambda event: canvas.configure(scrollregion=canvas.bbox("all"))
    )

    canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)

    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    # ----- column headers -----
    Label(
        scrollable_frame,
        text="Setting",
        font=("Arial", 10, "bold")
    ).grid(row=0, column=0, sticky="w", padx=10, pady=(5, 10))

    Label(
        scrollable_frame,
        text="Value",
        font=("Arial", 10, "bold")
    ).grid(row=0, column=1, sticky="w", padx=10, pady=(5, 10))

    Label(
        scrollable_frame,
        text="Description",
        font=("Arial", 10, "bold")
    ).grid(row=0, column=2, sticky="w", padx=10, pady=(5, 10))

    setting_widgets: dict[tuple[str, str], Entry | StringVar] = {}
    row_index = 1

    # ----- settings rows -----
    for category in settings.SETTINGS.get_categories():
        Label(
            scrollable_frame,
            text=category,
            font=("Arial", 11, "bold")
        ).grid(row=row_index, column=0, columnspan=3, sticky="w", padx=10, pady=(12, 6))
        row_index += 1

        for setting_name in settings.SETTINGS.get_setting_names(category):
            current_value = settings.SETTINGS.get_setting(category, setting_name)
            description = settings.SETTINGS.get_setting_description(category, setting_name)

            Label(
                scrollable_frame,
                text=setting_name
            ).grid(row=row_index, column=0, sticky="nw", padx=(20, 10), pady=4)

            setting_options = settings.SETTINGS.get_setting_options(category, setting_name)

            if setting_options is not None:
                selected_value = StringVar(
                    scrollable_frame,
                    value="" if current_value is None else str(current_value)
                )
                option_menu = OptionMenu(scrollable_frame, selected_value, *setting_options)
                option_menu.config(width=32)
                option_menu.grid(row=row_index, column=1, sticky="w", padx=10, pady=4)
                setting_widgets[(category, setting_name)] = selected_value
            else:
                if setting_name == "api_key":
                    entry = Entry(scrollable_frame, width=35, show="*")
                else:
                    entry = Entry(scrollable_frame, width=35)

                entry.insert(0, "" if current_value is None else str(current_value))
                entry.grid(row=row_index, column=1, sticky="w", padx=10, pady=4)
                setting_widgets[(category, setting_name)] = entry

            Label(
                scrollable_frame,
                text=description,
                wraplength=450,
                justify="left",
                anchor="w"
            ).grid(row=row_index, column=2, sticky="w", padx=10, pady=4)

            row_index += 1

    # ----- button row -----
    button_row = Frame(popup)
    button_row.pack(pady=10)

    Button(
        button_row,
        text="Save",
        command=lambda: _save_settings_from_popup(setting_widgets, popup)
    ).pack(side="left", padx=5)

    Button(
        button_row,
        text="Cancel",
        command=popup.destroy
    ).pack(side="left", padx=5)

    # ----- mouse wheel scrolling -----
    def _on_mousewheel(event):
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    canvas.bind_all("<MouseWheel>", _on_mousewheel)

    def _close_popup():
        canvas.unbind_all("<MouseWheel>")
        popup.destroy()

    popup.protocol("WM_DELETE_WINDOW", _close_popup)
