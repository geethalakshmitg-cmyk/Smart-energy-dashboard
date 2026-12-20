# Smart Energy Dashboard

A Flask-based household electricity dashboard using the UCI Individual Household Electric Power Consumption dataset. The app downloads the dataset automatically at startup; the dataset ZIP is intentionally not stored in this GitHub repository.

## Live demo

🚀 [Click here to open Smart Energy Dashboard](https://smart-energy-dashboard-mnv1.onrender.com)

## Features

- Household energy summaries and interactive charts.
- Daily, weekly, monthly and yearly views.
- Appliance/category pages using stable URL slugs.
- Appliance splits are labelled as estimates, not direct meter readings.
- Optional manual readings and threshold alerts.

## Deploy on Render

1. Upload these files to a public GitHub repository.
2. In Render, select **New + → Web Service** and connect the repository.
3. Choose Python 3. Use build command `pip install -r requirements.txt`.
4. Use start command `gunicorn app:app --workers 1 --threads 4 --timeout 300`.
5. Deploy. Render provides a public `onrender.com` URL. Add it to the Live demo section above.

The first start downloads and processes the dataset, so it may take several minutes. The free Render service sleeps after inactivity and can take a short time to wake. Its local storage is temporary, so manually entered records may reset after a restart.

## Dataset attribution

Georges Hebrail and Alice Berard (2006), **Individual Household Electric Power Consumption**, UCI Machine Learning Repository.

Official dataset page: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

DOI: https://doi.org/10.24432/C58K54

The UCI dataset is listed under CC BY 4.0. The appliance-level splits in this project are assumptions and must not be interpreted as directly measured appliance readings.
