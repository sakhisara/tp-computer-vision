"""Interface de stitching de deux ou trois images avec SIFT.
Installation : python -m pip install opencv-python numpy pillow
Exécution : python stitching_2_ou_3_images.py
Les photos doivent représenter la même scène avec des zones communes.
"""
import queue
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk


def homographie(image, centre):
    """Cherche la transformation d'une photo vers la photo centrale avec SIFT."""
    sift = cv2.SIFT_create(nfeatures=8000)
    p1, d1 = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
    p2, d2 = sift.detectAndCompute(cv2.cvtColor(centre, cv2.COLOR_BGR2GRAY), None)
    if d1 is None or d2 is None or len(d2) < 2:
        raise ValueError("Pas assez de détails pour aligner les photos.")
    paires = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    bonnes = [p[0] for p in paires if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(bonnes) < 10:
        raise ValueError("Trop peu de correspondances. Les photos doivent avoir une zone commune suffisante.")
    src = np.float32([p1[m.queryIdx].pt for m in bonnes]).reshape(-1, 1, 2)
    dst = np.float32([p2[m.trainIdx].pt for m in bonnes]).reshape(-1, 1, 2)
    H, retenus = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None or retenus is None or not np.isfinite(H).all():
        raise ValueError("Alignement impossible.")
    nombre = int(retenus.sum())
    if nombre < 10 or nombre / len(bonnes) < 0.20:
        raise ValueError("L'alignement n'est pas assez fiable. Essayez d'autres photos.")
    # Conserver exactement les correspondances utilisées pour l'homographie.
    valides = [m for m, ok in zip(bonnes, retenus.ravel()) if ok]
    return H, nombre, (p1, p2, valides)


def rectangle_interieur(masque):
    """Plus grand rectangle constitué uniquement de pixels valides (sans bordures vides).

    Recherche exacte par histogramme et pile, ligne par ligne.
    Le masque décrit la géométrie des photos : un vrai pixel noir reste valide.
    """
    hauteurs = np.zeros(masque.shape[1] + 1, dtype=np.int32)
    meilleur = (0, 0, 0, 0)
    aire_max = 0
    for y, ligne in enumerate(masque):
        hauteurs[:-1] = np.where(ligne > 0, hauteurs[:-1] + 1, 0)
        pile = []
        for x, h in enumerate(hauteurs):
            debut = x
            while pile and pile[-1][1] > h:
                gauche, hauteur = pile.pop()
                aire = hauteur * (x - gauche)
                if aire > aire_max:
                    aire_max = aire
                    meilleur = (gauche, y - hauteur + 1, x, y + 1)
                debut = gauche
            if h > 0 and (not pile or pile[-1][1] < h):
                pile.append((debut, int(h)))
    if aire_max == 0:
        raise ValueError("Aucune zone valide après assemblage.")
    return meilleur


def assembler_trois(images, informer=lambda texte: None):
    """SIFT + RANSAC, référence centrale, exposition, coutures et fusion multibande.

    Les images sont réduites à 1400 pixels sur leur plus grand côté pour
    limiter le temps de traitement et la mémoire. Les originales restent intactes.
    """
    positions = [i for i, image in enumerate(images) if image is not None]
    if len(positions) not in (2, 3):
        raise ValueError("Choisissez au moins deux images.")
    noms = ["Image gauche", "Image centre", "Image droite"]
    reduites = []
    for position in positions:
        image = images[position]
        h, w = image.shape[:2]
        facteur = min(1.0, 1400 / max(h, w))
        reduites.append(cv2.resize(image, (max(1, round(w * facteur)), max(1, round(h * facteur))),
                                   interpolation=cv2.INTER_AREA) if facteur < 1 else image.copy())
    # Garder le centre comme référence s'il est sélectionné ; sinon la droite.
    reference = positions.index(1) if 1 in positions else 1
    transformations = [np.eye(3) for _ in reduites]
    liens_reference = {}
    for i, image in enumerate(reduites):
        if i == reference:
            continue
        informer(f"Alignement SIFT : {noms[positions[i]]} vers {noms[positions[reference]]}…")
        H, nombre, liens = homographie(image, reduites[reference])
        transformations[i] = H
        liens_reference[i] = liens
    paires = []
    for i in range(len(reduites) - 1):
        j = i + 1
        if j == reference:
            points_i, points_j, matches = liens_reference[i]
        else:
            points_j, points_i, inverses = liens_reference[j]
            matches = [cv2.DMatch(_queryIdx=m.trainIdx, _trainIdx=m.queryIdx,
                                 _imgIdx=m.imgIdx, _distance=m.distance) for m in inverses]
        titre = f"{noms[positions[i]]} ↔ {noms[positions[j]]}"
        paires.append((titre, reduites[i], reduites[j], points_i, points_j, matches))
    nombres = [len(paire[-1]) for paire in paires]
    coins_tous = []
    for image, H in zip(reduites, transformations):
        h, w = image.shape[:2]
        coins = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        denominateurs = np.c_[coins.reshape(-1, 2), np.ones(4)] @ H[2]
        if (np.min(denominateurs) <= 0 <= np.max(denominateurs)
                or np.min(np.abs(denominateurs)) < 1e-6):
            raise ValueError("Déformation excessive : les photos ne s'alignent pas correctement.")
        coins_tous.append(cv2.perspectiveTransform(coins, H))
    coins = np.concatenate(coins_tous)
    if not np.isfinite(coins).all():
        raise ValueError("Transformation invalide.")
    xmin, ymin = np.floor(coins.min(axis=0).ravel()).astype(int)
    xmax, ymax = np.ceil(coins.max(axis=0).ravel()).astype(int)
    w, h = int(xmax - xmin), int(ymax - ymin)
    if w <= 0 or h <= 0 or w * h > 12_000_000:
        raise ValueError("Panorama trop grand ou mauvais alignement. Essayez des photos plus proches.")
    T = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], dtype=np.float64)
    deformees, masques = [], []
    informer("Projection des images autour de la référence…")
    for image, H in zip(reduites, transformations):
        deformees.append(cv2.warpPerspective(image, T @ H, (w, h)))
        # Masque géométrique indépendant des couleurs de l'image.
        source = np.full(image.shape[:2], 255, np.uint8)
        masque = cv2.warpPerspective(source, T @ H, (w, h), flags=cv2.INTER_NEAREST)
        masques.append(cv2.erode(masque, np.ones((3, 3), np.uint8),
                                borderType=cv2.BORDER_CONSTANT, borderValue=0))
    couverture = np.maximum.reduce(masques)
    coins_origine = [(0, 0)] * len(reduites)
    informer("Correction des différences de luminosité…")
    compensateur = cv2.detail.ExposureCompensator_createDefault(cv2.detail.ExposureCompensator_GAIN)
    compensateur.feed(coins_origine, deformees, masques)
    for i in range(len(reduites)):
        compensateur.apply(i, (0, 0), deformees[i], masques[i])
    informer("Recherche des raccords et fusion multibande…")
    # Les coutures sont cherchées à résolution réduite pour rester réactif.
    echelle = min(1.0, 700 / max(w, h))
    taille = (max(1, round(w * echelle)), max(1, round(h * echelle)))
    petites = [cv2.resize(im, taille).astype(np.float32) for im in deformees]
    petits_masques = [cv2.UMat(cv2.resize(m, taille, interpolation=cv2.INTER_NEAREST)) for m in masques]
    coutures = cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD")
    coutures.find(petites, coins_origine, petits_masques)
    fusion = cv2.detail_MultiBandBlender()
    fusion.setNumBands(9)
    fusion.prepare((0, 0, w, h))
    for image, masque, couture in zip(deformees, masques, petits_masques):
        couture = cv2.dilate(couture.get(), np.ones((3, 3), np.uint8))
        couture = cv2.resize(couture, (w, h), interpolation=cv2.INTER_NEAREST)
        fusion.feed(image.astype(np.int16), cv2.bitwise_and(masque, couture), (0, 0))
    panorama, masque_fusion = fusion.blend(None, None)
    panorama = np.clip(panorama, 0, 255).astype(np.uint8)
    couverture = cv2.bitwise_and(couverture, masque_fusion)
    informer("Recadrage des bordures vides…")
    x1, y1, x2, y2 = rectangle_interieur(couverture)
    recadre = panorama[y1:y2, x1:x2].copy()
    return panorama, recadre, nombres, paires


def dessiner_correspondances(image1, image2, points1, points2, liens, limite=50):
    """Afficher un sous-ensemble réparti des inliers RANSAC, sans recalcul SIFT."""
    # Trier par position spatiale et échantillonner pour éviter un paquet de lignes.
    tries = sorted(liens, key=lambda m: (points1[m.queryIdx].pt[0], points1[m.queryIdx].pt[1]))
    if limite and len(tries) > limite:
        indices = np.linspace(0, len(tries) - 1, limite, dtype=int)
        visibles = [tries[i] for i in indices]
    else:
        visibles = tries
    rendu = cv2.drawMatches(image1, points1, image2, points2, visibles, None,
                           matchColor=(80, 235, 110),
                           flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return rendu, len(visibles)


class Apercu(ttk.LabelFrame):
    def __init__(self, parent, titre):
        super().__init__(parent, text=titre, padding=7)
        self.source = None
        self.photo = None
        self.canvas = tk.Canvas(self, background="#dcd8df", width=300, height=180, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.redessiner)

    def afficher(self, image):
        self.source = (Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                       if image is not None else None)
        self.redessiner()

    def redessiner(self, event=None):
        self.canvas.delete("all")
        w, h = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        if self.source is None:
            self.photo = None
            self.canvas.create_text(w / 2, h / 2, text="Choisissez une image" if "Résultat" not in self.cget("text")
                                    else "Le panorama apparaîtra ici", fill="#55505c", font=("Segoe UI", 11))
            return
        miniature = self.source.copy()
        miniature.thumbnail((max(1, w - 12), max(1, h - 12)), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(miniature)
        self.canvas.create_image(w / 2, h / 2, image=self.photo)


class Application(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Stitching — Gauche • Centre • Droite")
        self.geometry(f"{min(1180, self.winfo_screenwidth() - 60)}x{min(800, self.winfo_screenheight() - 90)}")
        self.minsize(800, 580)
        self.configure(background="#edf1f7")
        self.images = [None, None, None]
        self.resultat = None
        self.panorama_complet = None
        self.panorama_recadre = None
        self.correspondances = None
        self.fenetre_liens = None
        self.occupe = False
        self.messages = queue.Queue()
        self.fichiers = []
        self.apercus = []
        self.boutons_choix = []
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background="#edf1f7")
        style.configure("TLabel", background="#edf1f7", font=("Segoe UI", 10))
        style.configure("TLabelframe", background="#edf1f7")
        style.configure("TLabelframe.Label", background="#edf1f7", foreground="#ac64c4", font=("Segoe UI", 11, "bold"))
        style.configure("TButton", font=("Segoe UI", 10), padding=(10, 7))
        style.configure("Titre.TLabel", font=("Segoe UI", 19, "bold"), foreground="#393245")
        cadre = ttk.Frame(self, padding=16)
        cadre.pack(fill="both", expand=True)
        ttk.Label(cadre, text="Assemblage de deux ou trois images", style="Titre.TLabel").pack(anchor="w")
        ttk.Label(cadre, text="Choisissez deux ou trois photos dans les emplacements correspondants. SIFT • Fusion multibande • Correction de luminosité.").pack(anchor="w", pady=(4, 12))
        grille = ttk.Frame(cadre)
        grille.pack(fill="both", expand=True)
        grille.rowconfigure(0, weight=1)
        for i, nom in enumerate(("Gauche", "Centre", "Droite")):
            grille.columnconfigure(i, weight=1, uniform="photos")
            bloc = ttk.Frame(grille)
            bloc.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0))
            apercu = Apercu(bloc, f"Image {nom.lower()}")
            apercu.pack(fill="both", expand=True)
            self.apercus.append(apercu)
            fichier = tk.StringVar(value="Aucun fichier sélectionné")
            self.fichiers.append(fichier)
            ttk.Label(bloc, textvariable=fichier, anchor="center", width=20).pack(fill="x", pady=4)
            bouton = ttk.Button(bloc, text=f"Choisir image {nom.lower()}", command=lambda index=i: self.choisir(index))
            bouton.pack(fill="x")
            self.boutons_choix.append(bouton)
        actions = ttk.Frame(cadre)
        actions.pack(fill="x", pady=12)
        self.bouton_assembler = ttk.Button(actions, text="Assembler les images", command=self.lancer, state="disabled")
        self.bouton_assembler.pack(side="left")
        self.bouton_sauver = ttk.Button(actions, text="Enregistrer le résultat", command=self.enregistrer, state="disabled")
        self.bouton_sauver.pack(side="left", padx=8)
        self.bouton_reset = ttk.Button(actions, text="Réinitialiser", command=self.reinitialiser)
        self.bouton_reset.pack(side="left")
        self.bouton_agrandir = ttk.Button(actions, text="Agrandir", command=self.agrandir, state="disabled")
        self.bouton_agrandir.pack(side="left", padx=8)
        options = ttk.Frame(cadre)
        options.pack(fill="x", pady=(0, 6))
        self.recadrer = tk.BooleanVar(value=True)
        self.case_recadrer = ttk.Checkbutton(options, text="Recadrer les bordures noires (une partie des bords sera coupée)",
                                             variable=self.recadrer, command=self.afficher_resultat)
        self.case_recadrer.pack(side="left")
        self.bouton_liens = ttk.Button(options, text="Voir les correspondances", command=self.ouvrir_correspondances, state="disabled")
        self.bouton_liens.pack(side="right")
        self.progression = ttk.Progressbar(actions, mode="indeterminate", length=130)
        self.progression.pack(side="right")
        self.apercu_resultat = Apercu(cadre, "Résultat du stitching")
        self.apercu_resultat.canvas.configure(height=250)
        self.apercu_resultat.pack(fill="both", expand=True)
        self.statut = tk.StringVar(value="Choisissez au moins deux images pour commencer.")
        ttk.Label(cadre, textvariable=self.statut, foreground="#a44bc3", wraplength=1000).pack(anchor="w", pady=(10, 0))
        self.after(100, self.verifier_messages)

    def actualiser_boutons(self):
        etat = "disabled" if self.occupe else "normal"
        for bouton in self.boutons_choix + [self.bouton_reset]:
            bouton.configure(state=etat)
        self.bouton_assembler.configure(state="normal" if not self.occupe and sum(im is not None for im in self.images) >= 2 else "disabled")
        self.bouton_agrandir.configure(state="normal" if not self.occupe and self.resultat is not None else "disabled")
        self.case_recadrer.configure(state=etat)
        self.bouton_liens.configure(state="normal" if not self.occupe and self.correspondances is not None else "disabled")
        self.bouton_sauver.configure(state="normal" if not self.occupe and self.resultat is not None else "disabled")

    def choisir(self, index):
        chemin = filedialog.askopenfilename(title=f"Choisir l’image {('gauche', 'centre', 'droite')[index]}",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("Tous les fichiers", "*.*")])
        if not chemin:
            return
        try:
            # Lecture compatible avec les chemins Windows contenant des accents.
            image = cv2.imdecode(np.fromfile(chemin, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Ce fichier n’est pas une image lisible.")
        except Exception as erreur:
            messagebox.showerror("Lecture impossible", str(erreur))
            return
        self.effacer_correspondances()
        self.images[index] = image
        self.fichiers[index].set(Path(chemin).name)
        self.apercus[index].afficher(image)
        self.resultat = None
        self.panorama_complet = None
        self.panorama_recadre = None
        self.apercu_resultat.afficher(None)
        nombre = sum(im is not None for im in self.images)
        self.statut.set(f"{nombre}/3 images chargées." + (" Cliquez sur Assembler." if nombre >= 2 else ""))
        self.actualiser_boutons()

    def lancer(self):
        if self.occupe or sum(im is not None for im in self.images) < 2:
            return
        self.occupe = True
        self.actualiser_boutons()
        self.progression.start(12)
        self.statut.set("Préparation du panorama SIFT…")
        threading.Thread(target=self.calculer, args=(tuple(self.images),), daemon=True).start()

    def calculer(self, images):
        # Le thread ne touche pas à Tkinter : communication par une file.
        try:
            resultat = assembler_trois(images, lambda texte: self.messages.put(("statut", texte)))
            self.messages.put(("resultat", resultat))
        except Exception as erreur:
            self.messages.put(("erreur", str(erreur)))

    def verifier_messages(self):
        try:
            while True:
                type_message, contenu = self.messages.get_nowait()
                if type_message == "statut":
                    self.statut.set(contenu)
                    continue
                self.occupe = False
                self.progression.stop()
                if type_message == "resultat":
                    self.panorama_complet, self.panorama_recadre, nombres, self.correspondances = contenu
                    self.afficher_resultat()
                    h, w = self.resultat.shape[:2]
                    details = " / ".join(str(n) for n in nombres)
                    self.statut.set(f"Assemblage terminé — {w} × {h} pixels. Correspondances RANSAC : {details}.")
                    self.ouvrir_correspondances()
                else:
                    self.statut.set("Échec de l’assemblage. Vérifiez les zones communes entre les photos.")
                    messagebox.showerror("Stitching impossible", contenu)
                self.actualiser_boutons()
        except queue.Empty:
            pass
        self.after(100, self.verifier_messages)

    def afficher_resultat(self):
        if self.panorama_complet is None:
            return
        self.resultat = self.panorama_recadre if self.recadrer.get() else self.panorama_complet
        self.apercu_resultat.afficher(self.resultat)
        h, w = self.resultat.shape[:2]
        self.statut.set(f"Panorama {'recadré' if self.recadrer.get() else 'complet'} — {w} × {h} pixels.")

    def agrandir(self):
        if self.resultat is None:
            return
        fenetre = tk.Toplevel(self)
        fenetre.title("Panorama — vue agrandie")
        fenetre.geometry(f"{min(1400, self.winfo_screenwidth() - 50)}x{min(850, self.winfo_screenheight() - 80)}")
        vue = Apercu(fenetre, "Résultat du stitching")
        vue.pack(fill="both", expand=True, padx=10, pady=10)
        vue.afficher(self.resultat)
        fenetre.bind("<Escape>", lambda event: fenetre.destroy())

    def effacer_correspondances(self):
        self.correspondances = None
        if self.fenetre_liens is not None and self.fenetre_liens.winfo_exists():
            self.fenetre_liens.destroy()
        self.fenetre_liens = None

    def ouvrir_correspondances(self):
        if self.correspondances is None:
            return
        if self.fenetre_liens is not None and self.fenetre_liens.winfo_exists():
            self.actualiser_correspondances()
            self.fenetre_liens.deiconify()
            self.fenetre_liens.lift()
            return
        fenetre = tk.Toplevel(self)
        self.fenetre_liens = fenetre
        fenetre.title("Correspondances SIFT entre les images sélectionnées")
        fenetre.geometry(f"{min(1250, self.winfo_screenwidth() - 60)}x{min(850, self.winfo_screenheight() - 90)}")
        fenetre.minsize(760, 520)
        cadre = ttk.Frame(fenetre, padding=12)
        cadre.pack(fill="both", expand=True)
        ttk.Label(cadre, text="Comment les images sont reliées", style="Titre.TLabel").pack(anchor="w")
        ttk.Label(cadre, text="Chaque ligne verte relie deux points reconnus comme le même détail. Seuls les points validés par RANSAC sont affichés.",
                  wraplength=1000).pack(anchor="w", pady=(4, 8))
        outils = ttk.Frame(cadre)
        outils.pack(fill="x", pady=(0, 8))
        ttk.Label(outils, text="Nombre de liens par paire :").pack(side="left")
        self.nombre_liens = tk.StringVar(value="50")
        choix = ttk.Combobox(outils, textvariable=self.nombre_liens,
                             values=("20", "50", "100", "200", "Tous"), state="readonly", width=7)
        choix.pack(side="left", padx=8)
        choix.bind("<<ComboboxSelected>>", lambda event: self.actualiser_correspondances())
        ttk.Label(outils, text="Les autres liens restent utilisés pour l'alignement.").pack(side="left")
        self.vues_liens = []
        for titre, *_ in self.correspondances:
            vue = Apercu(cadre, titre)
            vue.pack(fill="both", expand=True, pady=(0, 8))
            self.vues_liens.append(vue)
        ttk.Button(cadre, text="Fermer cette fenêtre", command=fenetre.destroy).pack(anchor="e", pady=(8, 0))
        fenetre.bind("<Escape>", lambda event: fenetre.destroy())
        self.actualiser_correspondances()

    def actualiser_correspondances(self):
        if self.correspondances is None:
            return
        limite = 0 if self.nombre_liens.get() == "Tous" else int(self.nombre_liens.get())
        for vue, paire in zip(self.vues_liens, self.correspondances):
            titre, image1, image2, points1, points2, matches = paire
            rendu, nombre = dessiner_correspondances(image1, image2, points1, points2, matches, limite)
            vue.configure(text=f"{titre} — {nombre} liens affichés / {len(matches)} validés")
            vue.afficher(rendu)

    def enregistrer(self):
        if self.resultat is None:
            return
        chemin = filedialog.asksaveasfilename(title="Enregistrer le panorama", initialfile="stitching_final.png",
            defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if not chemin:
            return
        try:
            ok, donnees = cv2.imencode(Path(chemin).suffix.lower(), self.resultat)
            if not ok:
                raise ValueError("Impossible d’encoder cette image.")
            donnees.tofile(chemin)
            self.statut.set(f"Résultat enregistré : {chemin}")
        except Exception as erreur:
            messagebox.showerror("Enregistrement impossible", str(erreur))

    def reinitialiser(self):
        self.effacer_correspondances()
        self.images = [None, None, None]
        self.resultat = None
        self.panorama_complet = None
        self.panorama_recadre = None
        for apercu, nom in zip(self.apercus, self.fichiers):
            apercu.afficher(None)
            nom.set("Aucun fichier sélectionné")
        self.apercu_resultat.afficher(None)
        self.statut.set("Choisissez au moins deux images pour commencer.")
        self.actualiser_boutons()


if __name__ == "__main__":
    Application().mainloop()
