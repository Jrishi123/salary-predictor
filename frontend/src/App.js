import React, { useState } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [form, setForm] = useState({
    age: "",
    gender: "Male",
    education_level: 1,
    job_title: "",
    years_of_experience: ""
  });

  const [salary, setSalary] = useState(null);

  const handleChange = (e) => {
    setForm({
      ...form,
      [e.target.name]: e.target.value
    });
  };

  const predictSalary = async () => {
    try {
      const response = await axios.post(
        "http://127.0.0.1:8000/predict",
        {
          age: Number(form.age),
          gender: form.gender,
          education_level: Number(form.education_level),
          job_title: form.job_title,
          years_of_experience: Number(form.years_of_experience)
        }
      );

      setSalary(response.data.predicted_salary);

    } catch (error) {
      console.error(error);
      alert("Prediction failed");
    }
  };

  return (
    <div className="container">
      <h1>Salary Predictor</h1>

      <input
        type="number"
        name="age"
        placeholder="Age"
        onChange={handleChange}
      />

      <select name="gender" onChange={handleChange}>
        <option>Male</option>
        <option>Female</option>
      </select>

      <input
        type="number"
        name="education_level"
        placeholder="Education Level"
        onChange={handleChange}
      />

      <input
        type="text"
        name="job_title"
        placeholder="Job Title"
        onChange={handleChange}
      />

      <input
        type="number"
        name="years_of_experience"
        placeholder="Years of Experience"
        onChange={handleChange}
      />

      <button onClick={predictSalary}>
        Predict Salary
      </button>

      {salary && (
        <h2>
          Predicted Salary: ${salary.toFixed(2)}
        </h2>
      )}
    </div>
  );
}

export default App;