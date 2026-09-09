"""Configuracion del entorno de ejecucion: multiprocessing seguro junto a la XPU.

Por que existe este modulo
--------------------------
Los workers del DataLoader son procesos aparte. En Linux, PyTorch los crea por
defecto con ``fork()``, que clona el proceso padre entero: memoria, descriptores
de archivo y mapeos de dispositivo, pero **solo el hilo que llama a fork()**.

El problema es que inicializar la XPU (basta con ``torch.xpu.is_available()``)
carga en el proceso el runtime de Intel (``libze_loader``, ``libsycl``,
``libur``, ``libigdrcl``, ``libigc``), levanta 2 hilos de fondo del driver y
abre descriptores contra ``/dev/dri/renderD*``. Si despues de eso se hace
``fork()``, cada worker nace con:

- una copia del contexto de Level Zero cuyos hilos de fondo ya no existen,
- mutexes internos del driver posiblemente tomados por un hilo que no se clono,
- descriptores y mapeos **compartidos** contra la GPU.

Ese estado es invalido. El worker puede funcionar un rato (solo hace CPU:
leer imagenes y augmentar), pero al terminar la epoca y morir, su teardown
libera objetos del runtime de Intel que el proceso padre **sigue usando**. El
padre queda con punteros colgados y muere de forma no determinista con
`general protection fault` o `segfault at 0` dentro de ``libtorch``.

Python 3.12 detecta esta situacion y avisa en cada worker creado:
``DeprecationWarning: This process is multi-threaded, use of fork() may lead to
deadlocks in the child``.

La solucion
-----------
``forkserver``: se levanta **un proceso servidor limpio antes de tocar la GPU**,
y los workers se clonan de ese servidor, no del proceso de entrenamiento. Asi
nunca heredan el contexto de la XPU. Medido en este proyecto (8 workers, 6
epocas): ``fork`` -> 48 avisos de fork inseguro; ``forkserver`` -> 0.

Se descarto ``spawn`` porque en este entorno los workers mueren con ``SIGABRT``
al arrancar, ademas de exigir el guard ``if __name__ == "__main__":`` en todo
script de entrada.

Uso
---
``setup_multiprocessing()`` tiene que llamarse **antes** de la primera
operacion con la XPU. `train.train()` ya lo hace como primer paso; desde un
notebook conviene llamarlo en la primera celda, antes de cualquier
``torch.xpu.*``.
"""
import multiprocessing as mp
import warnings
from typing import Sequence

#: Metodo de arranque de los workers. Ver el docstring del modulo.
DEFAULT_START_METHOD = "forkserver"

#: Modulos que el proceso servidor precarga, para que cada worker arranque con
#: ellos ya importados. Ninguno de estos inicializa la GPU (importar `torch` no
#: carga el runtime de la XPU; eso solo pasa al llamar a `torch.xpu.*`).
#: Importar `ultralytics` ademas ejecuta su `cv2.setNumThreads(0)`, que evita
#: que OpenCV levante sus propios hilos dentro de cada worker.
DEFAULT_PRELOAD = ("torch", "ultralytics.data.dataset")

#: Librerias cuyo mapeo en el proceso delata que el driver de la GPU ya se
#: cargo de verdad (con sus hilos de fondo y sus descriptores contra
#: /dev/dri/renderD*). Medido en este equipo: `import torch` deja el proceso en
#: 16 hilos y sin ninguna de estas; el primer `torch.xpu.*` las carga las tres
#: y sube a 18 hilos.
#:
#: A proposito NO estan `libsycl` ni `libur_loader`: van linkeadas dentro de la
#: build `+xpu` de libtorch y aparecen con el solo `import torch`, asi que
#: usarlas como senal da un falso positivo permanente.
#:
#: `torch.xpu.is_initialized()` tampoco sirve: devuelve False despues de
#: `torch.xpu.is_available()`, cuando el driver ya esta cargado.
_GPU_DRIVER_MARKERS = ("libze_loader", "libigdrcl", "libigc")

_configured: str | None = None


def _in_child_process() -> bool:
    """Indica si este proceso es un hijo de multiprocessing (o esta naciendo).

    No alcanza con ``multiprocessing.parent_process()``: esa funcion lee un
    global que recien se completa en ``BaseProcess._bootstrap``, o sea
    **despues** de que el hijo importe los modulos que necesita para
    deserializarse. Justo en esa ventana es cuando un worker importa
    `yolo_train.data`, asi que hay que mirar tambien la marca ``_inheriting``,
    que multiprocessing pone mientras dura esa fase.
    """
    if mp.parent_process() is not None:
        return True
    return bool(getattr(mp.current_process(), "_inheriting", False))


def gpu_driver_loaded() -> bool:
    """Indica si el runtime de la GPU Intel ya esta cargado en este proceso.

    Returns:
        True si alguna libreria del stack de Level Zero / SYCL figura en los
        mapeos de memoria del proceso. En plataformas sin ``/proc`` devuelve
        False (no se puede saber, se asume que no).
    """
    try:
        with open("/proc/self/maps", "r") as fh:
            maps = fh.read()
    except OSError:
        return False
    return any(marker in maps for marker in _GPU_DRIVER_MARKERS)


def setup_multiprocessing(
    method: str = DEFAULT_START_METHOD,
    preload: Sequence[str] = DEFAULT_PRELOAD,
) -> str:
    """Deja listo un metodo de arranque de procesos seguro para usar con XPU.

    Es idempotente: la primera llamada arranca el servidor de procesos y las
    siguientes devuelven el metodo ya configurado sin hacer nada.

    Args:
        method: ``"forkserver"`` (recomendado), ``"spawn"`` o ``"fork"``.
            ``"fork"`` se acepta para poder reproducir el comportamiento viejo,
            pero emite un aviso porque es el que causa los crashes.
        preload: Modulos que precarga el proceso servidor (solo aplica a
            ``forkserver``). Deben ser modulos que NO inicialicen la GPU.

    Returns:
        El nombre del metodo configurado, listo para pasarse como
        ``multiprocessing_context`` de un ``DataLoader``.
    """
    global _configured
    if _configured is not None:
        return _configured

    # Dentro de un proceso hijo esto no debe hacer nada. Los workers importan
    # `yolo_train.data` (queda referenciado por `worker_init_fn`), y de ahi
    # pueden llegar hasta aca; un worker levantando su propio servidor de
    # procesos no tiene sentido y ademas revienta: si el hijo todavia esta
    # deserializando su configuracion, `multiprocessing` aborta con
    # "An attempt has been made to start a new process before the current
    # process has finished its bootstrapping phase".
    if _in_child_process():
        _configured = method
        return _configured

    if method == "fork":
        warnings.warn(
            "start method 'fork': los workers heredan el contexto de la XPU y el "
            "entrenamiento puede morir con segfault en un limite de epoca. "
            "Usar 'forkserver'.",
            RuntimeWarning,
            stacklevel=2,
        )
        _configured = method
        return _configured

    # Si el driver ya esta cargado, el servidor se clona de un proceso que ya
    # tiene el contexto de la GPU adentro y se pierde la garantia. No es fatal
    # (el servidor no hace trabajo de GPU), pero conviene avisar porque la
    # solucion es trivial: llamar a esta funcion mas temprano.
    if gpu_driver_loaded():
        warnings.warn(
            "El runtime de la GPU ya estaba cargado al configurar multiprocessing: "
            "los workers se clonaran de un servidor que hereda ese contexto. "
            "Llama a setup_multiprocessing() antes de cualquier torch.xpu.* "
            "(en un notebook, en la primera celda).",
            RuntimeWarning,
            stacklevel=2,
        )

    ctx = mp.get_context(method)
    if method == "forkserver":
        ctx.set_forkserver_preload(list(preload))
        # Arranca el servidor ahora, mientras el proceso todavia esta limpio.
        # Si se dejara para el primer worker, el servidor se crearia recien
        # durante el entrenamiento, cuando la XPU ya esta inicializada.
        from multiprocessing import forkserver

        forkserver.ensure_running()

    _configured = method
    return _configured


def current_start_method() -> str | None:
    """Devuelve el metodo configurado por `setup_multiprocessing`, o None."""
    return _configured
