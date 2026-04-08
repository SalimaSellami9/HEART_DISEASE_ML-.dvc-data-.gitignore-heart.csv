document.getElementById("predict-btn").addEventListener("click", async () => {

    // Exemple de données patient
    const patient = {
        age: 55,
        sex: 1,
        cp: 3,
        trestbps: 140,
        chol: 220,
        fbs: 0,
        restecg: 1,
        thalach: 150,
        exang: 0,
        oldpeak: 2.3,
        slope: 2,
        ca: 0,
        thal: 2
    };

    try {
        const response = await fetch("http://127.0.0.1:8000/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(patient)
        });

        const result = await response.json();

        document.getElementById("metrics").innerHTML = `
            <p><b>Prediction :</b> ${result.prediction}</p>
            <p><b>Probability :</b> ${result.probability}</p>
        `;

    } catch (error) {
        console.error(error);
        alert("Erreur connexion API");
    }

});