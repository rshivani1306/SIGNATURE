import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T

from PIL import Image

import tkinter as tk
from tkinter import filedialog, messagebox


# ============================================================
# AASCN SIGNATURE FRAUD DETECTION
# ============================================================


# ============================================================
# 1. PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "aascn_signature_model.pt"
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data",
    "train"
)


# ============================================================
# 2. IMAGE EXTENSIONS
# ============================================================

IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff"
)


# ============================================================
# 3. CHANNEL ATTENTION
# ============================================================

class ChannelAttention(nn.Module):

    def __init__(
        self,
        channels,
        reduction=8
    ):

        super().__init__()

        self.avg_pool = (
            nn.AdaptiveAvgPool2d(1)
        )

        self.max_pool = (
            nn.AdaptiveMaxPool2d(1)
        )

        self.mlp = nn.Sequential(

            nn.Conv2d(
                channels,
                channels // reduction,
                1,
                bias=False
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Conv2d(
                channels // reduction,
                channels,
                1,
                bias=False
            )
        )


    def forward(self, x):

        avg_out = self.mlp(
            self.avg_pool(x)
        )

        max_out = self.mlp(
            self.max_pool(x)
        )

        return torch.sigmoid(
            avg_out + max_out
        )


# ============================================================
# 4. SPATIAL ATTENTION
# ============================================================

class SpatialAttention(nn.Module):

    def __init__(
        self,
        kernel_size=7
    ):

        super().__init__()

        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size,
            padding=kernel_size // 2,
            bias=False
        )


    def forward(self, x):

        avg_out = torch.mean(
            x,
            dim=1,
            keepdim=True
        )

        max_out, _ = torch.max(
            x,
            dim=1,
            keepdim=True
        )

        pooled = torch.cat(
            [
                avg_out,
                max_out
            ],
            dim=1
        )

        return torch.sigmoid(
            self.conv(pooled)
        )


# ============================================================
# 5. ATTENTION BLOCK
# ============================================================

class AttentionBlock(nn.Module):

    def __init__(
        self,
        channels
    ):

        super().__init__()

        self.channel_att = (
            ChannelAttention(
                channels
            )
        )

        self.spatial_att = (
            SpatialAttention()
        )


    def forward(self, x):

        x = x * self.channel_att(x)

        x = x * self.spatial_att(x)

        return x


# ============================================================
# 6. CONVOLUTION STAGE
# ============================================================

class ConvStage(nn.Module):

    def __init__(
        self,
        in_ch,
        out_ch,
        pool=True
    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_ch,
                out_ch,
                3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                out_ch
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Conv2d(
                out_ch,
                out_ch,
                3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                out_ch
            ),

            nn.ReLU(
                inplace=True
            )
        )

        self.attn = (
            AttentionBlock(
                out_ch
            )
        )

        self.pool = (

            nn.MaxPool2d(2)

            if pool

            else nn.Identity()
        )


    def forward(self, x):

        x = self.block(x)

        x = self.attn(x)

        x = self.pool(x)

        return x


# ============================================================
# 7. SIGNATURE EMBEDDING NETWORK
# ============================================================

class SignatureEmbeddingNet(nn.Module):

    def __init__(
        self,
        in_channels=1,
        embed_dim=256
    ):

        super().__init__()

        self.stages = nn.Sequential(

            ConvStage(
                in_channels,
                32
            ),

            ConvStage(
                32,
                64
            ),

            ConvStage(
                64,
                128
            ),

            ConvStage(
                128,
                256,
                pool=False
            )
        )

        self.global_pool = (
            nn.AdaptiveAvgPool2d(1)
        )

        self.fc = nn.Sequential(

            nn.Linear(
                256,
                embed_dim
            ),

            nn.BatchNorm1d(
                embed_dim
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Linear(
                embed_dim,
                embed_dim
            )
        )


    def forward(self, x):

        x = self.stages(x)

        x = self.global_pool(x)

        x = x.flatten(1)

        x = self.fc(x)

        return F.normalize(
            x,
            p=2,
            dim=1
        )


# ============================================================
# 8. DYNAMIC FUSION HEAD
# ============================================================

class DynamicFusionHead(nn.Module):

    def __init__(
        self,
        embed_dim=256,
        hidden=128
    ):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(
                embed_dim * 4,
                hidden
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Dropout(
                0.3
            ),

            nn.Linear(
                hidden,
                hidden // 2
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Linear(
                hidden // 2,
                1
            )
        )


    def forward(
        self,
        f1,
        f2
    ):

        diff = torch.abs(
            f1 - f2
        )

        prod = f1 * f2

        relation = torch.cat(
            [
                f1,
                f2,
                diff,
                prod
            ],
            dim=1
        )

        return self.net(
            relation
        ).squeeze(1)


# ============================================================
# 9. AASCN MODEL
# ============================================================

class AASCN(nn.Module):

    def __init__(
        self,
        in_channels=1,
        embed_dim=256
    ):

        super().__init__()

        self.encoder = (
            SignatureEmbeddingNet(
                in_channels,
                embed_dim
            )
        )

        self.fusion_head = (
            DynamicFusionHead(
                embed_dim
            )
        )


    def forward(
        self,
        x1,
        x2
    ):

        f1 = self.encoder(x1)

        f2 = self.encoder(x2)

        logit = self.fusion_head(
            f1,
            f2
        )

        return (
            logit,
            f1,
            f2
        )


# ============================================================
# 10. GET IMAGES
# ============================================================

def get_images(folder):

    images = []

    if not os.path.isdir(folder):

        return images

    for file in os.listdir(folder):

        if file.lower().endswith(
            IMAGE_EXTENSIONS
        ):

            images.append(
                os.path.join(
                    folder,
                    file
                )
            )

    return images


# ============================================================
# 11. FIND WRITER FOLDERS
# ============================================================

def find_reference_folders(
    selected_path
):

    selected_path = os.path.abspath(
        selected_path
    )

    selected_folder = os.path.dirname(
        selected_path
    )

    folder_name = os.path.basename(
        selected_folder
    ).lower()


    # --------------------------------------------------------
    # IMAGE IS INSIDE genuine OR forged
    # --------------------------------------------------------

    if folder_name in (
        "genuine",
        "forged"
    ):

        writer_folder = os.path.dirname(
            selected_folder
        )

        genuine_folder = os.path.join(
            writer_folder,
            "genuine"
        )

        forged_folder = os.path.join(
            writer_folder,
            "forged"
        )

        genuine_images = get_images(
            genuine_folder
        )

        forged_images = get_images(
            forged_folder
        )

        return (
            genuine_images,
            forged_images,
            os.path.basename(
                writer_folder
            )
        )


    # --------------------------------------------------------
    # SEARCH DATA/TRAIN
    # --------------------------------------------------------

    for root, dirs, files in os.walk(
        DATA_DIR
    ):

        if os.path.basename(
            root
        ).lower() == "genuine":

            writer_folder = os.path.dirname(
                root
            )

            forged_folder = os.path.join(
                writer_folder,
                "forged"
            )

            genuine_images = get_images(
                root
            )

            forged_images = get_images(
                forged_folder
            )

            if (
                genuine_images
                and
                forged_images
            ):

                return (
                    genuine_images,
                    forged_images,
                    os.path.basename(
                        writer_folder
                    )
                )


    return [], [], "Unknown"


# ============================================================
# 12. LOAD IMAGE
# ============================================================

def load_image(
    image_path,
    transform,
    device
):

    try:

        image = Image.open(
            image_path
        ).convert("RGB")

        image = transform(
            image
        )

        image = image.unsqueeze(
            0
        )

        image = image.to(
            device
        )

        return image

    except Exception as e:

        print(
            "Image loading error:"
        )

        print(
            image_path
        )

        print(e)

        return None


# ============================================================
# 13. MAIN FUNCTION
# ============================================================

def verify_single_file():

    print()
    print("=" * 60)

    print(
        "       AASCN SIGNATURE FRAUD DETECTION"
    )

    print("=" * 60)


    # ========================================================
    # CHECK MODEL
    # ========================================================

    if not os.path.exists(
        MODEL_PATH
    ):

        print()
        print(
            "ERROR: aascn_signature_model.pt not found."
        )

        print()
        print(
            "Put it inside:"
        )

        print(
            BASE_DIR
        )

        return


    # ========================================================
    # SELECT IMAGE
    # ========================================================

    root = tk.Tk()

    root.withdraw()

    root.attributes(
        "-topmost",
        True
    )


    selected_path = (
        filedialog.askopenfilename(

            title="Select Signature Image",

            initialdir=DATA_DIR,

            filetypes=[
                (
                    "Image Files",
                    "*.jpg *.jpeg *.png "
                    "*.bmp *.tif *.tiff"
                )
            ]
        )
    )


    root.destroy()


    if not selected_path:

        print(
            "No image selected."
        )

        return


    print()

    print(
        "Selected image:"
    )

    print(
        selected_path
    )


    # ========================================================
    # ACTUAL FOLDER
    # ========================================================

    selected_folder = os.path.basename(
        os.path.dirname(
            selected_path
        )
    ).lower()


    if selected_folder == "genuine":

        expected_result = "GENUINE"

    elif selected_folder == "forged":

        expected_result = "FORGED"

    else:

        expected_result = "UNKNOWN"


    # ========================================================
    # FIND REFERENCES
    # ========================================================

    (
        genuine_images,
        forged_images,
        writer_name
    ) = find_reference_folders(
        selected_path
    )


    if not genuine_images:

        print(
            "ERROR: Genuine folder not found."
        )

        return


    if not forged_images:

        print(
            "ERROR: Forged folder not found."
        )

        return


    # ========================================================
    # DEVICE
    # ========================================================

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"
    )


    print(
        "Device:",
        device
    )


    # ========================================================
    # LOAD AASCN
    # ========================================================

    model = AASCN(
        in_channels=1,
        embed_dim=256
    ).to(device)


    try:

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=device
        )


        if (
            isinstance(
                checkpoint,
                dict
            )
            and
            "state_dict" in checkpoint
        ):

            checkpoint = checkpoint[
                "state_dict"
            ]


        # Remove module. prefix if present

        if isinstance(
            checkpoint,
            dict
        ):

            new_checkpoint = {}

            for key, value in checkpoint.items():

                if key.startswith(
                    "module."
                ):

                    key = key[
                        7:
                    ]

                new_checkpoint[
                    key
                ] = value

            checkpoint = new_checkpoint


        model.load_state_dict(
            checkpoint
        )


    except Exception as e:

        print()
        print(
            "ERROR: AASCN model could not be loaded."
        )

        print(e)

        return


    model.eval()


    # ========================================================
    # IMAGE TRANSFORM
    # ========================================================

    transform = T.Compose([

        T.Grayscale(
            num_output_channels=1
        ),

        T.Resize(
            (155, 155)
        ),

        T.ToTensor(),

        T.Normalize(
            mean=[0.5],
            std=[0.5]
        )

    ])


    # ========================================================
    # LOAD TEST IMAGE
    # ========================================================

    test_image = load_image(
        selected_path,
        transform,
        device
    )


    if test_image is None:

        return


    # ========================================================
    # TEST EMBEDDING
    # ========================================================

    with torch.no_grad():

        test_embedding = (
            model.encoder(
                test_image
            )
        )


    # ========================================================
    # GENUINE SCORE
    # ========================================================

    genuine_scores = []


    with torch.no_grad():

        for image_path in genuine_images[:5]:

            if os.path.abspath(
                image_path
            ) == os.path.abspath(
                selected_path
            ):

                continue


            ref_image = load_image(
                image_path,
                transform,
                device
            )


            if ref_image is None:

                continue


            ref_embedding = (
                model.encoder(
                    ref_image
                )
            )


            score = F.cosine_similarity(

                test_embedding,

                ref_embedding

            ).item()


            genuine_scores.append(
                score
            )


    # ========================================================
    # FORGED SCORE
    # ========================================================

    forged_scores = []


    with torch.no_grad():

        for image_path in forged_images[:5]:

            ref_image = load_image(
                image_path,
                transform,
                device
            )


            if ref_image is None:

                continue


            ref_embedding = (
                model.encoder(
                    ref_image
                )
            )


            score = F.cosine_similarity(

                test_embedding,

                ref_embedding

            ).item()


            forged_scores.append(
                score
            )


    # ========================================================
    # CHECK SCORES
    # ========================================================

    if not genuine_scores:

        print(
            "ERROR: Genuine images could not be processed."
        )

        return


    if not forged_scores:

        print(
            "ERROR: Forged images could not be processed."
        )

        return


    # ========================================================
    # AVERAGE
    # ========================================================

    genuine_score = (
        sum(genuine_scores)
        /
        len(genuine_scores)
    )


    forged_score = (
        sum(forged_scores)
        /
        len(forged_scores)
    )


    # ========================================================
    # CONVERT -1 TO +1
    # INTO 0 TO 1
    # ========================================================

    genuine_probability = (
        genuine_score + 1
    ) / 2


    forged_probability = (
        forged_score + 1
    ) / 2


    # ========================================================
    # PREDICTION
    # ========================================================

    if (
        genuine_probability
        >=
        forged_probability
    ):

        prediction = "GENUINE"

        confidence = (

            genuine_probability
            /
            (
                genuine_probability
                +
                forged_probability
                +
                1e-8
            )

        ) * 100


    else:

        prediction = "FORGED"

        confidence = (

            forged_probability
            /
            (
                genuine_probability
                +
                forged_probability
                +
                1e-8
            )

        ) * 100


    # ========================================================
    # SELECTED FILE ACCURACY
    # ========================================================
    #
    # This checks whether the AASCN prediction matches the
    # known genuine/forged folder of the selected image.
    #
    # It is NOT the overall dataset accuracy.
    # ========================================================

    if expected_result != "UNKNOWN":

        if prediction == expected_result:

            selected_accuracy = 100.0

        else:

            selected_accuracy = 0.0

    else:

        selected_accuracy = 0.0


    # ========================================================
    # CONSOLE OUTPUT
    # ========================================================

    print()
    print("=" * 60)

    print(
        "Test Signature      :",
        os.path.basename(
            selected_path
        )
    )

    print(
        "Expected Result     :",
        expected_result
    )

    print(
        "Genuine Score       :",
        f"{genuine_probability * 100:.2f}%"
    )

    print(
        "Forged Score        :",
        f"{forged_probability * 100:.2f}%"
    )

    print(
        "Confidence          :",
        f"{confidence:.2f}%"
    )

    print(
        "Result              :",
        prediction
    )

    print(
        "Accuracy            :",
        f"{selected_accuracy:.2f}%"
    )

    print("=" * 60)


    # ========================================================
    # RESULT WINDOW
    # ========================================================

    result_window = tk.Tk()

    result_window.title(
        "AASCN Signature Fraud Detection"
    )

    result_window.geometry(
        "650x600"
    )

    result_window.resizable(
        False,
        False
    )


    tk.Label(

        result_window,

        text=(
            "AASCN SIGNATURE FRAUD DETECTION"
        ),

        font=(
            "Arial",
            20,
            "bold"
        )

    ).pack(
        pady=25
    )


    tk.Label(

        result_window,

        text=(
            "File: "
            +
            os.path.basename(
                selected_path
            )
        ),

        font=(
            "Arial",
            12
        )

    ).pack(
        pady=10
    )


    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    tk.Label(

        result_window,

        text=(
            "RESULT: "
            +
            prediction
        ),

        font=(
            "Arial",
            26,
            "bold"
        )

    ).pack(
        pady=20
    )


    # --------------------------------------------------------
    # CONFIDENCE
    # --------------------------------------------------------

    tk.Label(

        result_window,

        text=(
            "CONFIDENCE: "
            +
            f"{confidence:.2f}%"
        ),

        font=(
            "Arial",
            18
        )

    ).pack(
        pady=10
    )


    # --------------------------------------------------------
    # GENUINE SCORE
    # --------------------------------------------------------

    tk.Label(

        result_window,

        text=(
            "Genuine Score: "
            +
            f"{genuine_probability * 100:.2f}%"
        ),

        font=(
            "Arial",
            14
        )

    ).pack(
        pady=5
    )


    # --------------------------------------------------------
    # FORGED SCORE
    # --------------------------------------------------------

    tk.Label(

        result_window,

        text=(
            "Forged Score: "
            +
            f"{forged_probability * 100:.2f}%"
        ),

        font=(
            "Arial",
            14
        )

    ).pack(
        pady=5
    )


    # --------------------------------------------------------
    # EXPECTED
    # --------------------------------------------------------

    tk.Label(

        result_window,

        text=(
            "Folder Label: "
            +
            expected_result
        ),

        font=(
            "Arial",
            14
        )

    ).pack(
        pady=10
    )


    # --------------------------------------------------------
    # ACCURACY
    # --------------------------------------------------------

    tk.Label(

        result_window,

        text=(
            "ACCURACY: "
            +
            f"{selected_accuracy:.2f}%"
        ),

        font=(
            "Arial",
            17,
            "bold"
        )

    ).pack(
        pady=15
    )


    # --------------------------------------------------------
    # CLOSE
    # --------------------------------------------------------

    tk.Button(

        result_window,

        text="CLOSE",

        font=(
            "Arial",
            12,
            "bold"
        ),

        width=15,

        height=2,

        command=result_window.destroy

    ).pack(
        pady=15
    )


    result_window.mainloop()


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    verify_single_file()